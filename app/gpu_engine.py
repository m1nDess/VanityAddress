"""Builds the CUDA kernels and runs batches on the GPU."""
import ctypes
import glob
import hashlib
import os
import struct
import tempfile
import time

import cuda
import crypto_ref as ref
import fe_gen
import sha512_gen

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "kernels")
CACHE = os.path.join(HERE, "cache")

MAX_RULES = 8
RULE_STRUCT = struct.Struct("<8I48s")   # must match `struct Rule` in address.cuh
HIT_STRUCT = struct.Struct("<4I")
L0_BYTES = 2 * 8192                     # two 65536-bit maps, see level0_pass in address.cuh
KEY_VARIANTS = ref.KEY_VARIANTS         # addresses per point in private-key mode (keysearch.cu)

DEFAULT_OPTIONS = {
    "SEED_THREADS": 256,
    "SEED_MINBLOCKS": 1,
    "PBKDF2_UNROLL": 1,
    "PBKDF2_GEN": 1,       # use the generated, pipe-balanced SHA-512 (sha512_gen.py)
    "PBKDF2_XOR": 0,       # alternate the two HMAC contexts in a single compression loop
    "PBKDF2_SHARED": 0,    # keep the two HMAC contexts in per-thread shared columns
    "SEED_PTXAS_O1": 0,    # separate seed module, no change to the assembler options for addresses
    "GEN_BALANCE": 0,      # pair the schedule additions in the seed module
    "DERIVE_FAST": 0,      # fixed master HMAC key, one-use child HMACs and single-address path
    "DERIVE_SINGLE_MINBLOCKS": 3,
    # fractions of SHA-512 ops moved from the ALU to the FMA pipe (see sha512_gen.generate)
    "GEN_XADD": 0.0, "GEN_RADD": 0.0, "GEN_RROT": 0.0, "GEN_SADD": 0.0, "GEN_SROT": 0.0, "GEN_SSHR": 0.0,
    "ROT_MODE": 1,
    "FE_ASM": 1,           # field arithmetic as PTX carry chains (fe_gen.py); 0 = plain C reference
    "DERIVE_THREADS": 256,
    "DERIVE_MINBLOCKS": 4,  # 1024 threads per SM: the kernel waits on table lookups and block barriers,
                            # more warps hide that (measured: 1 -> 2 blocks +40%, 2 -> 4 another +10..25%)
    "EC_WBITS": 16,        # fixed-base window bits (table: 64 MB for 16)
    "EC_BATCH_INV": 1,
    "KEY_THREADS": 256,    # private-key mode
    "KEY_MINBLOCKS": 2,
    "KEY_INTERLEAVE": 0,   # separate even and odd bits for the six Keccak inputs per point
    "KEY_BATCH": 512,      # private-key mode: one field inversion per 2*KEY_BATCH+1 points (x6 keys each)
    "DERIVE_CHUNK": 16,    # seed mode: addresses of one phrase that share a field inversion
}


# Tuning that was measured on one GPU generation only, keyed by the major compute capability.
# 12 = Blackwell. See docs/performance/experiments.md for the RTX 5070 Ti trials.
ARCH_OPTIONS = {
    12: {
        "GEN_XADD": 1.0,                     # fastest in the two-stream BIP39 comparison
        "PBKDF2_XOR": 1, "PBKDF2_SHARED": 1, "GEN_BALANCE": 1, "SEED_PTXAS_O1": 1, "DERIVE_FAST": 1,
        "FE_SQR": 1, "FE_MAD": 2,            # symmetric square and paired 32-bit multiply-add chains
        "DERIVE_MINBLOCKS": 2, "DERIVE_CHUNK": 20, "EC_TREE_INV": 1,
        "EC_WBITS": 19,                       # 416 MiB, compact final row
        "KEY_BATCH": 256, "KEY_INTERLEAVE": 1, "KECCAK_FUSE": 1, "KECCAK_UNROLL": 8,
        "TRON_PACK": 1,                       # regroup candidates before SHA256d
    },
}


def default_options(cc_major, overrides=None):
    return {**DEFAULT_OPTIONS, **ARCH_OPTIONS.get(cc_major, {}), **(overrides or {})}


def _read(name):
    with open(os.path.join(KDIR, name), encoding="utf-8") as f:
        return f.read()


def wordlist_source():
    vals, lens = [], []
    for w in ref.WORDS:
        b = w.encode().ljust(8, b"\x00")
        vals.append(f"0x{int.from_bytes(b, 'big'):016x}ULL")
        lens.append(str(len(w)))
    rows = ",\n".join(", ".join(vals[i:i + 6]) for i in range(0, 2048, 6))
    lrows = ",".join(lens)
    return (f"__device__ const u64 g_words[2048] = {{\n{rows}}};\n"
            f"__device__ const u8 g_wlen[2048] = {{{lrows}}};\n")


def tron_weights():
    """Digits of the version byte and the five address limb weights, low groups first."""
    weights = [0x41 << 192] + [1 << shift for shift in range(160, 0, -32)]
    base = 58 ** 4
    rows = [", ".join(str(w // base ** j % base) for w in weights) for j in range(8)]
    return "__constant__ u32 b58_w4[8][6] = {" + ", ".join("{" + row + "}" for row in rows) + "};"


def build_source(options, part="all"):
    """Keep the original single-module build for other GPUs and dev tools."""
    if part not in ("all", "seed", "addresses"):
        raise ValueError(f"Unknown CUDA module {part}")
    defs = "".join(f"#define {k} {v}\n" for k, v in options.items() if not k.startswith("GEN_"))
    gen = ""
    if options.get("PBKDF2_GEN"):
        knobs = {k[4:].lower(): float(v) for k, v in options.items() if k.startswith("GEN_")}
        if part == "addresses":
            knobs.pop("balance", None)
        if (part != "addresses" and options.get("PBKDF2_SHARED") and options.get("PBKDF2_XOR")
                and options.get("SEED_THREADS", 256) <= 256):
            knobs["round0_only"] = 1
        gen, _ = sha512_gen.generate(knobs)
    common = (_read("common.cuh") + "\n#define SHA_CH(e, f, g) ((g) ^ ((e) & ((f) ^ (g))))\n"
              "#define SHA_MAJ(a, b, c) (((a) & (b)) | ((c) & ((a) | (b))))\n")
    parts = [defs, common, gen, _read("sha2.cuh")]
    if part != "addresses":
        parts.extend([wordlist_source(), _read("seed.cu")])
    if part != "seed":
        field = _read("field.cuh") + (fe_gen.generate() if options.get("FE_ASM") else "")
        parts.extend([field, _read("secp256k1.cuh"), _read("keccak.cuh"), tron_weights(),
                      _read("address.cuh"), _read("derive.cu"), _read("key_keccak.cuh"), _read("keysearch.cu")])
    return "\n".join(parts)


def seed_compile_options(options):
    return ("--ptxas-options=-O1",) if options.get("SEED_PTXAS_O1") else ()


def g_table_bytes():
    """table[j*255 + b-1] = b * 256^j * G for j < 32, b in 1..255, as x||y in 8 LE u32 limbs each."""
    path = os.path.join(CACHE, "g_table.bin")
    if os.path.exists(path):
        data = open(path, "rb").read()
        if hashlib.sha256(data[32:]).digest() == data[:32]:
            return data[32:]
    out = bytearray()
    base = ref.G
    for _ in range(32):
        cur = base
        for _b in range(255):
            out += cur[0].to_bytes(32, "little") + cur[1].to_bytes(32, "little")
            cur = ref.point_add(cur, base)
        for _d in range(8):
            base = ref.point_add(base, base)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "wb") as f:
        f.write(hashlib.sha256(out).digest() + out)
    return bytes(out)


class GpuEngine:
    def __init__(self, device=0, options=None, max_hits=4096):
        self.dev = cuda.Device(device)
        self.options = default_options(self.dev.cc[0], options)
        if self.options["EC_WBITS"] > 16 and "EC_WBITS" not in (options or {}):
            # Leave room for CUDA stacks, tables and both streams on a busy GPU.
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            cuda._check(cuda._drv.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)), "cuMemGetInfo")
            if free.value < (2 << 30):
                self.options["EC_WBITS"] = 16
        seed_flags = seed_compile_options(self.options)
        src = build_source(self.options, "addresses" if seed_flags else "all")
        t = time.time()
        cubin = self._compile_cached(src)
        seed_cubin = self._compile_cached(build_source(self.options, "seed"), seed_flags) if seed_flags else None
        self.compile_time = time.time() - t
        self.mod = cuda.Module(cubin)
        self.seed_mod = cuda.Module(seed_cubin) if seed_cubin else self.mod
        self.k_seed = self.seed_mod.function("bip39_seed")
        self.k_derive = {"eth": self.mod.function("derive_eth"), "tron": self.mod.function("derive_tron")}
        self.k_single = self.k_derive
        if self.options["DERIVE_FAST"] and not self.options.get("DERIVE_PROFILE"):
            self.k_single = {net: self.mod.function(f"derive_{net}_single") for net in self.k_derive}
        self.k_key = {"eth": self.mod.function("key_eth"), "tron": self.mod.function("key_tron")}
        self.table = self._build_table()
        self._upload_jg()
        self.max_hits = max_hits
        self.filt = cuda.Buffer(L0_BYTES)      # private-key mode: level-0 maps (patterns.pack_level0)
        self.filt.zero()
        self.rules_ptr, _ = self.mod.global_ptr("g_rules")
        self.nrules_ptr, _ = self.mod.global_ptr("g_nrules")
        self.cks_ptr, _ = self.mod.global_ptr("g_need_checksum")
        self.pf_ptr, self.pf_size = self.mod.global_ptr("g_pf")
        self.tmod_ptr, self.tmod_size = self.mod.global_ptr("g_tmod")          # TRON ending test: constants
        self.tmtab_ptr, self.tmtab_size = self.mod.global_ptr("g_tmod_tab")    # ... and its byte table
        self.batch = 0
        self.sets = []

    def unload_modules(self):
        if self.seed_mod is not self.mod:
            self.seed_mod.unload()
        self.mod.unload()

    def _compile_cached(self, src, flags=()):
        """NVRTC takes ~13 s for these kernels; reuse the CUBIN while source, GPU arch and NVRTC match."""
        key = hashlib.sha256(f"{src}|{self.dev.arch}|{cuda.nvrtc_version()}|{flags}".encode()).hexdigest()[:24]
        path = os.path.join(CACHE, f"kernel_{self.dev.arch}_{key}.cubin")
        try:
            with open(path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            pass
        cubin, _ = cuda.compile_cubin(src, self.dev.arch, flags)
        os.makedirs(CACHE, exist_ok=True)
        # Concurrent first starts may compile the same pair of modules.
        tmp = tempfile.NamedTemporaryFile(dir=CACHE, delete=False)
        try:
            with tmp:
                tmp.write(cubin)
            os.replace(tmp.name, path)
        finally:
            if os.path.exists(tmp.name):
                os.remove(tmp.name)
        # keep only a few recent builds (benchmarks compile many variants)
        try:
            old = sorted(glob.glob(os.path.join(CACHE, "kernel_*.cubin")), key=os.path.getmtime)[:-8]
        except FileNotFoundError:
            # Another process already pruned the cache during the scan.
            return cubin
        for f in old:
            try:
                os.remove(f)
            except OSError:
                pass
        return cubin

    def _build_table(self):
        base8 = cuda.Buffer(32 * 255 * 64)
        base8.upload(g_table_bytes())
        w = self.options["EC_WBITS"]
        if w == 8:
            return base8
        # Only the reachable part of the top row. Unused rows would truncate
        # some multiples to zero on the 256-bit scalar used by ec_gen_table.
        rows, tail = divmod(256, w)
        total = rows * ((1 << w) - 1) + (1 << tail) - 1
        table = cuda.Buffer(total * 64)
        gen = self.mod.function("ec_gen_table")
        gen.launch((total + 127) // 128, 128, [table.arg, base8.arg, ctypes.c_uint32(total)])
        self.dev.synchronize()
        base8.free()
        return table

    def _upload_jg(self):
        """c_jG[j-1] = j*G and c_stepG = (2H+1)*G (affine) for the private-key walk."""
        h = self.options["KEY_BATCH"]
        pts, p = [], ref.G
        for _ in range(2 * h + 1):
            pts.append(p)
            p = ref.point_add(p, ref.G)
        enc = lambda q: q[0].to_bytes(32, "little") + q[1].to_bytes(32, "little")
        for name, data in (("c_jG", b"".join(enc(q) for q in pts[:h])), ("c_stepG", enc(pts[2 * h]))):
            ptr, size = self.mod.global_ptr(name)
            assert size == len(data)
            buf = ctypes.create_string_buffer(data, len(data))
            cuda._check(cuda._drv.cuMemcpyHtoD_v2(cuda.CUdeviceptr(ptr), buf, ctypes.c_size_t(len(data))), name)

    @property
    def key_span(self):
        """Points per thread per private-key batch (consecutive keys around the batch centre)."""
        return 2 * self.options["KEY_BATCH"] + 1

    @property
    def keys_per_batch(self):
        """Addresses checked per thread per private-key batch: every point gives KEY_VARIANTS keys."""
        return self.key_span * KEY_VARIANTS

    # -- configuration
    def info(self):
        return {
            "name": self.dev.name, "arch": self.dev.arch, "sms": self.dev.sm_count,
            "seed_regs": self.k_seed.num_regs, "seed_local": self.k_seed.local_bytes,
            "derive_regs": self.k_derive["eth"].num_regs, "derive_local": self.k_derive["eth"].local_bytes,
            "key_regs": self.k_key["eth"].num_regs, "key_local": self.k_key["eth"].local_bytes,
            "window_bits": self.options["EC_WBITS"], "table_bytes": self.table.nbytes,
            "compile_s": round(self.compile_time, 2),
        }

    def wave_size(self):
        bs = self.options["SEED_THREADS"]
        return self.k_seed.occupancy_blocks(bs) * bs * self.dev.sm_count

    def key_threads(self):
        """Threads for one full wave of the private-key kernel (every thread walks its own chain)."""
        bs = self.options["KEY_THREADS"]
        return self.k_key["eth"].occupancy_blocks(bs) * bs * self.dev.sm_count

    def key_batch_limit(self, nrules):
        """One key may hit every rule. Keep the 32-bit hit counter from wrapping."""
        worst = self.key_threads() * self.keys_per_batch * max(1, nrules)
        limit = (2**32 - 1) // worst
        if limit < 1:
            raise ValueError("A single key batch exceeds the GPU hit counter capacity")
        return min(4096, limit)

    def alloc(self, batch, nsets=2):
        self.batch = batch
        self.sets = []
        for _ in range(nsets):
            s = {
                "entropy": cuda.Buffer(batch * 32),
                "base": cuda.Buffer(self.key_threads() * 32),
                "seeds": cuda.Buffer(batch * 64),
                "hits": cuda.Buffer(self.max_hits * 16),
                "count": cuda.Buffer(4),
                "stream": cuda.Stream(),
                "host_entropy": None,
            }
            self.sets.append(s)

    def set_rules(self, rules_packed, need_checksum, filters=None):
        """rules_packed: list of bytes (RULE_STRUCT), at most MAX_RULES; filters: patterns.pack_filters
        of the rules' prefilters (None = no prefilters: every address goes to the scoring).
        Waits for the batches in flight first, so no kernel ever sees half-updated rules."""
        for s in self.sets:
            s["stream"].synchronize()
        filters = filters or {}
        blob = b"".join(rules_packed).ljust(MAX_RULES * RULE_STRUCT.size, b"\x00")
        pf = b"".join(filters.get("prefilters") or []).ljust(self.pf_size, b"\x00")   # all zero = PF_NONE
        assert len(pf) == self.pf_size
        level0 = filters.get("level0") or (b"\xff" if rules_packed else b"\x00") * L0_BYTES
        assert len(level0) == L0_BYTES
        tmod, tmtab = filters.get("tmod") or (bytes(self.tmod_size), b"")             # zero count = test off
        assert len(tmod) == self.tmod_size and len(tmtab) in (0, self.tmtab_size)
        for ptr, data in ((self.rules_ptr, blob), (self.nrules_ptr, struct.pack("<I", len(rules_packed))),
                          (self.cks_ptr, struct.pack("<I", 1 if need_checksum else 0)), (self.pf_ptr, pf),
                          (self.filt.ptr.value, level0), (self.tmtab_ptr, tmtab), (self.tmod_ptr, tmod)):
            if data:
                buf = ctypes.create_string_buffer(data, len(data))
                cuda._check(cuda._drv.cuMemcpyHtoD_v2(cuda.CUdeviceptr(ptr), buf, ctypes.c_size_t(len(data))), "rules")

    # -- execution
    def launch(self, si, entropy: bytes, network: str, n=None, dbg=None, seed_only=False, naddr=1):
        """Enqueue one batch of n seed phrases on buffer set si (async). Of every phrase the addresses
        m/44'/coin'/0'/0/0 .. naddr-1 are checked; a hit's `step` is the address index."""
        s = self.sets[si]
        n = n or self.batch
        st = s["stream"]
        s["host_entropy"] = entropy
        s["n"] = n * (1 if seed_only else naddr)      # addresses checked
        s["entropy"].upload(entropy, stream=st)
        s["count"].zero(stream=st)
        bs = self.options["SEED_THREADS"]
        self.k_seed.launch((n + bs - 1) // bs, bs, [s["entropy"].arg, s["seeds"].arg, ctypes.c_uint32(n)], stream=st)
        if not seed_only:
            bd = self.options["DERIVE_THREADS"]
            kernels = self.k_single if naddr == 1 else self.k_derive
            kernels[network].launch((n + bd - 1) // bd, bd,
                                    [s["seeds"].arg, self.table.arg, ctypes.c_uint32(n), ctypes.c_uint32(naddr),
                                     s["hits"].arg, s["count"].arg, ctypes.c_uint32(self.max_hits),
                                     dbg.arg if dbg else ctypes.c_uint64(0)], stream=st)

    def launch_keys(self, si, base: bytes, network: str, nbatch: int, dbg=None):
        """Private-key mode (async): thread i walks the points (k0_i - H + offset) * G for offset in
        [0, nbatch*key_span), where k0_i is its 32 random bytes of `base` read as a little-endian integer
        and H = KEY_BATCH, and checks the KEY_VARIANTS addresses of each point (see key_of)."""
        s = self.sets[si]
        st = s["stream"]
        nthreads = len(base) // 32
        assert nthreads <= self.key_threads()
        s["host_entropy"] = base
        s["n"] = nthreads * nbatch * self.keys_per_batch
        s["base"].upload(base, stream=st)
        s["count"].zero(stream=st)
        bs = self.options["KEY_THREADS"]
        self.k_key[network].launch((nthreads + bs - 1) // bs, bs,
                                   [s["base"].arg, self.table.arg, self.filt.arg, ctypes.c_uint32(nthreads),
                                    ctypes.c_uint32(nbatch), s["hits"].arg, s["count"].arg,
                                    ctypes.c_uint32(self.max_hits), dbg.arg if dbg else ctypes.c_uint64(0)], stream=st)

    def key_of(self, base: bytes, gid: int, code: int) -> int:
        """Private key of a private-key-mode hit: code = offset * KEY_VARIANTS + variant."""
        offset, v = divmod(code, KEY_VARIANTS)
        k0 = int.from_bytes(base[gid * 32:(gid + 1) * 32], "little")
        return ref.key_variant((k0 - self.options["KEY_BATCH"] + offset) % ref.N, v)

    def collect(self, si):
        """Wait for buffer set si; returns (entropy/base bytes, [(gid, rule, score, step)], total_hits)."""
        s = self.sets[si]
        s["stream"].synchronize()
        cnt = struct.unpack("<I", s["count"].download(4))[0]
        hits = []
        if cnt:
            m = min(cnt, self.max_hits)
            raw = s["hits"].download(m * 16)
            hits = [HIT_STRUCT.unpack_from(raw, i * 16) for i in range(m)]
        return s["host_entropy"], hits, cnt
