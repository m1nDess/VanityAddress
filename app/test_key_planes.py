"""Differential test for the Blackwell key path. No wallets are saved or printed."""
import hashlib

import crypto_ref as ref
import cuda
import patterns
from gpu_engine import GpuEngine


def check(eng, base, net, batches, specs):
    eng.dev.make_current()
    rules = [patterns.parse_rule(s, net) for s in specs]
    thresholds = [patterns.threshold(r, 0) for r in rules]
    filters = patterns.pack_filters([patterns.prefilter(r, net, t) for r, t in zip(rules, thresholds)])
    eng.set_rules([patterns.pack(r, t) for r, t in zip(rules, thresholds)],
                  patterns.need_checksum(rules, net), filters)
    eng.launch_keys(0, base, net, batches)
    _, hits, count = eng.collect(0)
    if count != len(hits):
        raise AssertionError("Hit buffer overflow")
    return sorted(hits)


def main():
    # Two full warps and a partial warp, covering both TRON queue paths.
    nt, nb = 67, 2
    base = hashlib.shake_256(b"VanitySeed synthetic key format test").digest(nt * 32)
    engines = [GpuEngine(options={"KEY_INTERLEAVE": flag, "KECCAK_FUSE": 1, "TRON_PACK": 1})
               for flag in (0, 1)]
    per = engines[0].keys_per_batch * nb
    raw = None
    for eng in engines:
        eng.dev.make_current()
        eng.alloc(1, nsets=1)
        buf = cuda.Buffer(nt * per * 20)
        for net in ("eth", "tron"):
            eng.set_rules([], False)
            eng.launch_keys(0, base, net, nb, dbg=buf)
            eng.collect(0)
            output = buf.download()
            if raw is None:
                raw = output
            elif output != raw:
                raise AssertionError(f"Raw address mismatch on {net}")
        buf.free()
    print(nt * per, "raw addresses per network, all variants OK")

    # Exercise normal (non-debug) filtering. Include the last point so a
    # missed tail in a partial warp or a wrong batch offset fails the test.
    for net in ("eth", "tron"):
        last = raw[-20:]
        address = ref.eth_address(last)[2:] if net == "eth" else ref.tron_address(last)
        prefix = {"position": "start", "value": address[:5], "case_sensitive": True}
        suffix = {"position": "end", "value": address[-6:]}
        groups = [[prefix], [suffix], [prefix, suffix], [{"position": "any", "value": address[6:14]}]]
        if net == "tron":
            groups += [[{"position": "end", "value": address[-k:]}] for k in (7, 8)]
            # Last variant of the final centre in a full warp, where the
            # packed TRON queue may contain fewer than 32 entries at exit.
            centre = (nb - 1) * engines[0].keys_per_batch + engines[0].options["KEY_BATCH"] * 6 + 5
            at = 20 * (31 * per + centre)
            other = ref.tron_address(raw[at:at+20])
            groups += [[suffix, {"position": "end", "value": other[-8:]}]]
        for idx, specs in enumerate(groups):
            expected, actual = [check(e, base, net, nb, specs) for e in engines]
            if actual != expected or not any(gid == nt - 1 and step == per - 1 for gid, _, _, step in actual):
                raise AssertionError(f"Mismatch on {net} group {idx}, counts {len(expected)}, {len(actual)}")
            if net == "tron" and idx == len(groups) - 1:
                if not any(gid == 31 and ri == 1 and step == centre for gid, ri, _, step in actual):
                    raise AssertionError("Missing hit from last centre of a full warp")
        print(net, len(groups), "nonempty comparisons with debug off OK")
    print("ALL OK")


if __name__ == "__main__":
    main()
