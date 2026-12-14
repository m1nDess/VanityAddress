"""Exercise rare filter passes, non-aligned blocks and the tail of the TRON candidate queue.

    python test_fast_paths.py

Uses synthetic inputs in RAM. No access to found/ and no key material printed.
"""
import ctypes
import random

import crypto_ref as ref
import cuda
import gpu_engine as gpu
import patterns as p

CHECK = r"""
extern "C" __global__ void check_filter(const u32 *input, const Prefilter *pf, u32 *ok, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ok[i] = prefilter_pass(*pf, input + i * 5);
}
"""


def filters(eng):
    # Compile the actual filter code without the expensive key and seed kernels.
    src = "\n".join([gpu._read("common.cuh"), gpu.tron_weights(),
                     gpu._read("address.cuh").split("// Level-0 filter")[0], CHECK])
    mod = cuda.Module(cuda.compile_cubin(src, eng.dev.arch)[0])
    kernel = mod.function("check_filter")
    rng = random.Random(20261214)

    def verify(net, spec, words, expected=None):
        rule = p.parse_rule(spec, net)
        pf = p.prefilter(rule, net, p.threshold(rule, 0))
        data = b"".join(b"".join(x[j:j+4][::-1] for j in range(0, 20, 4)) for x in words)
        packed = p.pack_prefilter(pf)
        n = len(words)
        raw, par, ok = cuda.Buffer(n*20), cuda.Buffer(len(packed)), cuda.Buffer(n*4)
        raw.upload(data)
        par.upload(packed)
        kernel.launch((n + 127) // 128, 128, [raw.arg, par.arg, ok.arg, ctypes.c_uint32(n)])
        eng.dev.synchronize()
        passed = list(memoryview(ok.download()).cast("I"))
        if expected is None:
            assert all(passed), (spec, passed.index(0))
        else:
            assert passed == expected, spec

    # Force every offset including unaligned word boundaries and a short rightmost suffix.
    for pattern in ("abc", "dea?beeF", "??DeAdBeEf??", "?00??000?0", "7" * 40):
        text = pattern.lower().replace("?", "b")
        words = [bytes.fromhex(("1"*i + text).ljust(40, "2")) for i in range(41-len(text))]
        verify("eth", {"position": "any", "value": pattern}, words)
    words = [bytes.fromhex(("1"*i + "a"*7).ljust(40, "2")) for i in range(34)]
    verify("eth", {"type": "run", "position": "any", "min": 7}, words)
    words = [rng.randbytes(20) for _ in range(4096)] + [bytes([v])*20 for v in range(256)]
    for item, k in [({"class": "digits"}, 25), ({"class": "letters"}, 15),
                    ({"value": "0"}, 3), ({"value": "b"}, 2)]:
        spec = dict(item, type="count", min=k)
        rule = p.parse_rule(spec, "eth")
        expected = [p.score(rule, "0x"+w.hex(), "eth")[0] >= k for w in words]
        verify("eth", spec, words, expected)

    # Construct integers N with a run at each offset, including a carry into
    # the upper groups. The filter only knows N >> 32. The checksum may take
    # any value for this necessary-condition test.
    words = []
    for pos in range(26):
        for c in ref.B58:
            for other in ("1", "z", "x"):
                s = "T" + ("M"*pos + c*8).ljust(33, other)
                num = p._b58_value(s)
                if num >> 192 == 0x41:
                    words.append((num >> 32).to_bytes(21, "big")[1:])
    verify("tron", {"type": "run", "position": "any", "min": 8}, words)
    print("raw filters OK, including", len(words), "TRON run samples")
    mod.unload()


def packed_tron(eng):
    # Two full warps and a short warp. Include a prefix too, so both ways to
    # enter the queue are exercised and the exact set covers thousands of hits.
    rng = random.Random(2026)
    threads, batches = 67, 2
    inputs = rng.randbytes(threads * 32)
    per = eng.keys_per_batch * batches
    dbg = cuda.Buffer(threads * per * 20)
    eng.set_rules([], False)
    eng.launch_keys(0, inputs, "tron", batches, dbg=dbg)
    eng.collect(0)
    raw = dbg.download()
    texts = [ref.tron_address(raw[i:i+20]) for i in range(0, len(raw), 20)]
    # At the end of the last batch each thread visits the centre (v=5) last.
    last = (batches - 1) * eng.keys_per_batch + eng.options["KEY_BATCH"] * 6 + 5
    for length in (6, 7, 8):
        suffixes = [texts[g*per + last][-length:] for g in (0, 31, 32, 63, 66)]
        rules = [p.parse_rule({"position": "end", "value": s}, "tron") for s in suffixes]
        rules.append(p.parse_rule({"position": "start", "value": "TMx"}, "tron"))
        pf = p.pack_filters([p.prefilter(r, "tron", r["min"]) for r in rules])
        assert pf["tmod"]
        eng.set_rules([p.pack(r, r["min"]) for r in rules], False, pf)
        eng.launch_keys(0, inputs, "tron", batches)
        _, hits, count = eng.collect(0)
        expected = set()
        for i, text in enumerate(texts):
            if text.startswith("TMx"):
                expected.add((i // per, len(suffixes), 2, i % per))
            end = text[-length:]
            if end in suffixes:
                for j, s in enumerate(suffixes):
                    if end == s:
                        expected.add((i // per, j, length, i % per))
        assert set(hits) == expected and count == len(hits) == len(expected), (length, count, len(expected))
        print("TRON suffix", length, "matches", count, "including last candidates OK")


def chunk_edges(eng):
    # A partial thread block, one entry past a chunk and the largest UI setting.
    rng = random.Random(123)
    n = 259
    data = rng.randbytes(32*n)
    eng.set_rules([], False)
    for net in ("eth", "tron"):
        for naddr in (21, 100):
            dbg = cuda.Buffer(n * naddr * 20)
            eng.launch(0, data, net, n=n, dbg=dbg, naddr=naddr)
            eng.collect(0)
            raw = dbg.download()
            for g in (0, 255, 256, n-1):
                for i in sorted({0, 19, 20, naddr-1}):
                    start = (g*naddr+i)*20
                    value = raw[start:start+20]
                    addr = ref.tron_address(value) if net == "tron" else ref.eth_address(value)
                    assert addr == ref.wallet_from_entropy(data[32*g:32*g+32], net, i)["address"]
            print(net, naddr, "chunk and block boundaries OK")


if __name__ == "__main__":
    engine = gpu.GpuEngine(max_hits=16384)
    engine.alloc(1024, nsets=1)
    filters(engine)
    packed_tron(engine)
    chunk_edges(engine)
    print("ALL OK")
