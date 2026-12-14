"""Synthetic BIP39 regression test. Never reads or writes wallet files."""
import hashlib
import struct

import cuda
import crypto_ref as ref
from gpu_engine import GpuEngine


def edge_cases():
    # 23 equal 11-bit word indices, three zero bits and the computed checksum.
    unit = sum(1 << (11 * j + 3) for j in range(23))
    extremes = [(unit * i).to_bytes(32, "big") for i in (1007, 509)]
    boundary = [b"\xff" * 10 + hashlib.sha256(b"edge" + i.to_bytes(4, "little")).digest()[:22]
                for i in (10, 26, 61)]
    cases = extremes + boundary
    if [len(ref.entropy_to_mnemonic(x).encode()) for x in cases] != [95, 215, 127, 128, 129]:
        raise AssertionError("Unexpected synthetic fixture lengths")
    return cases


def check_streams(eng):
    edges = edge_cases()
    batches = []
    for si, net in enumerate(("eth", "tron")):
        # Distinct inputs on each stream and a boundary case in the partial block.
        n = 257 + 2 * si
        fill = hashlib.shake_256(net.encode()).digest(32 * (n - len(edges)))
        data = b"".join(edges[:-1]) + fill + edges[-1]
        dbg = cuda.Buffer(20 * n)
        eng.launch(si, data, net, n=n, dbg=dbg, naddr=1)
        batches.append((si, net, data, n, dbg))
        edges.reverse()
    for si, net, data, n, dbg in reversed(batches):
        eng.collect(si)
        seeds = eng.sets[si]["seeds"].download(n * 64)
        addresses = dbg.download()
        for i in range(n):
            entropy = data[32*i:32*i+32]
            # GPU output is eight big-endian words stored as little-endian uint64.
            actual = struct.pack(">8Q", *struct.unpack_from("<8Q", seeds, i * 64))
            if actual != ref.mnemonic_to_seed(ref.entropy_to_mnemonic(entropy)):
                raise AssertionError(f"{net} seed mismatch at row {i}")
            if i < len(edges) - 1 or i == n - 1:
                body = addresses[20*i:20*i+20]
                addr = ref.eth_address(body) if net == "eth" else ref.tron_address(body)
                if addr != ref.wallet_from_entropy(entropy, net, 0)["address"]:
                    raise AssertionError(f"{net} address mismatch at row {i}")
        print(net, n, "full seeds against hashlib,", len(edges), "account-0 addresses OK")


def seed_batch(eng, data):
    eng.launch(0, data, "eth", n=len(data) // 32, seed_only=True)
    eng.collect(0)
    return eng.sets[0]["seeds"].download(2 * len(data))


def main():
    n = 65537
    data = hashlib.shake_256(b"synthetic BIP39 differential test").digest(n * 32)
    eng = GpuEngine()
    eng.alloc(n, nsets=2)
    eng.set_rules([], False)
    check_streams(eng)
    current = seed_batch(eng, data)
    control = GpuEngine(options={"PBKDF2_XOR": 0, "SEED_PTXAS_O1": 0, "GEN_BALANCE": 0})
    control.alloc(n, nsets=1)
    reference = seed_batch(control, data)
    if current != reference:
        i = next(i for i, (x, y) in enumerate(zip(current, reference)) if x != y)
        raise AssertionError(f"Differential seed mismatch at row {i // 64}, byte {i % 64}")
    print(n, "full seeds against control OK")
    print("ALL OK")


if __name__ == "__main__":
    main()
