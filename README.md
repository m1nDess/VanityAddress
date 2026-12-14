# Vanity Address

**English** | [Русский](README.ru.md)

**[14 Dec 2026 comparison and experiment log (Russian)](docs/performance/experiments.md)** · [GPU data](docs/performance/gpu.csv) · [CPU data](docs/performance/cpu.txt)

The tables below give estimates from the original release. [Paired BIP39 tests on an RTX 5070 Ti](docs/performance/bip39.md) reached 986 thousand phrases/s for ETH and 984 thousand for TRON with one address per phrase. With 100 addresses per phrase the rates were 68.2 and 69.1 million addresses/s respectively. These rates exclude CPU re-verification of hits and storage.

A GPU generator of vanity wallet addresses for Ethereum and TRON with a local web interface (English and Russian). It works in two modes:

| Mode | What you get | Speed (RTX 5070 Ti) |
|---|---|---|
| **Seed phrases** | A 24-word BIP39 phrase without a passphrase. By default one address of the phrase is checked: `m/44'/60'/0'/0/0` (ETH: MetaMask, Trust) or `m/44'/195'/0'/0/0` (TRON: TronLink, Trust) | **~880 thousand phrases/s** |
| **Seed phrases, N addresses per phrase** | The same, but the first N accounts of the phrase are checked (`…/0/0` … `…/0/N-1`); the address found is account #1…N of that phrase | **8 million addresses/s** at N=10, **16 million** at N=20, **57 million** at N=100 |
| **Private keys** | A bare key of 64 hex characters (imported into MetaMask / TronLink as a "private key") | **~2.5 billion/s** |

## Getting started

You need Windows, an NVIDIA GPU with a driver that supports CUDA 13, and Python 3.10+.

```
git clone https://github.com/m1nDess/VanityAddress.git
cd VanityAddress
run.bat
```

The first start creates `.venv` and installs `nvidia-cuda-nvrtc` (NVIDIA's official runtime compiler, ~90 MB).
Neither the CUDA Toolkit nor Visual Studio is needed. The kernels are compiled for your GPU in about 15 seconds and are then taken from the cache in `app/cache`.
The page opens at `http://127.0.0.1:8777/`. Options: `run.bat --port 9000 --no-browser`.

The language of the interface is switched in the top bar (RU / EN); the first time it follows the language of the browser.

## What you can search for

| Rule | Positions | Example |
|---|---|---|
| Pattern (`?` = any character) | start / end / anywhere | `dead`, `dead????????beef`, `TRX` |
| Run of characters (one character, a set, or "any") | start / end / start + end / anywhere (the longest run) | `0` × N; the set `8B` → `888BB88BBBB` |
| Number of characters | the whole address | the most digits, letters, a given character or characters of a set |

In "run" and "number" rules you can give several characters at once, for example `8B` (spaces and commas between them do not matter). Then every character of the set counts, in any order and mix: `888BB88BBBB` is a run of 11. An empty field in a "run" rule still means a run of any single character.

"Run" and "number" rules have two modes:
- **"save all with ≥ N"** saves every match;
- **"improvements only"** is an endless search that saves only an address better than the previous one (for example, the longest run of equal characters).

A pattern has no modes: every address that matches it is saved and the search goes on — until you or auto-stop end it. For a pattern at the start or the end of the address you can set how many of its characters must match ("characters matched ≥ N"); an empty field means the whole pattern. A pattern "anywhere" is always matched whole.

Up to 8 rules can be active at once. For every rule the interface shows the odds and the expected search time.

**Auto-stop.** The "stop the search after N finds" box (above the start button) ends the search by itself as soon as N wallets are saved; extra matches of the same batch are not saved. Without it the search runs until it is stopped. The settings are locked while a search is running: change them after stopping it.

Address specifics:
- **ETH**: 40 hex characters. Case is ignored by default, but exact EIP-55 case can be switched on (for example `DeAd`). Every case-sensitive letter makes the search 2× longer.
- **TRON**: base58 without `0 O I l`, case matters. The second character of an address can only be `9`, `A–H`, `J–N` or `P–Z`, so `Ta…` or `T1…` are impossible: the interface will say so. The odds for the start of an address are computed exactly.

## Addresses per phrase

Almost all the work on a phrase is the 2048 rounds of PBKDF2 that BIP39 demands; deriving one more address from a ready seed is about 180 times cheaper. That is why seed-phrase mode lets you choose how many accounts of each phrase to check: 1 (the default), 5, 10, 20, 50 or 100.

| Addresses per phrase | 1 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| Addresses per second | 0.88 M | 4.3 M | 8.3 M | 16 M | 34 M | 57 M |
| Search speed-up | ×1 | ×4.8 | ×9.5 | ×18 | ×39 | ×65 |

What it means in practice:
- The address found is not necessarily the first account of the phrase. Every find shows its path (`m/44'/60'/0'/0/7`) and account number (#8).
- **MetaMask** and **TronLink** create further accounts of one phrase in exactly this way: they increase the last index of the path. After importing the phrase press "Add account" until the right number appears. That is 10 clicks on average at N=20 and 50 at N=100.
- Wallets that show only one address per phrase (Trust Wallet) will not see such an account: keep 1 for them, or import the private key of the find.
- The private key of every address found is saved too, so it can be used without adding accounts.

## Speed and expected time

These are average times. A particular find may come 3 times sooner or 3 times later.

**Seed phrases.** Every phrase needs PBKDF2-HMAC-SHA512 with 2048 iterations (≈4100 SHA-512 compressions), and there is no way around it: that is how BIP39 works.

| ETH, start or end | 5 chars | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| 1 address per phrase | 1 s | 19 s | 5 min | 1.4 h | 22 h | 14 days |
| 20 addresses per phrase | < 1 s | 1 s | 17 s | 4.5 min | 1.2 h | 19 h |
| 100 addresses per phrase | < 1 s | < 1 s | 5 s | 75 s | 20 min | 5.3 h |

| TRON | 5 chars | 6 | 7 |
|---|---|---|---|
| start (after `T`), 1 address | 5 min | 4.7 h | 12 days |
| start (after `T`), 20 addresses | 17 s | 16 min | 16 h |
| end, 1 address | 12 min | 12 h | — |
| end, 20 addresses | 41 s | 40 min | 1.6 days |

**Private keys**. Speed varies by rule. ETH uses bitwise prefilters for patterns anywhere, runs and counts. TRON can filter fixed endings of six or more characters and case-sensitive runs of eight or more. See the [experiment log](docs/performance/experiments.md) for per-rule results.

| | 7 chars | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|
| ETH start / end | < 1 s | 2 s | 28 s | 7.5 min | 2 h | 32 h |
| TRON start (after `T`) | 6 min | 6 h | — | — | — | — |
| TRON end | 15 min | 13.5 h | 33 days | — | — | — |

### What makes it fast (measured with `app/bench*.py`, `app/throughput.py`, `app/microbench.py`)

Everything comes down to how the GPU's compute unit is built. Blackwell has two pipes: an integer one (shifts `SHF`, logic `LOP3`) and a multiplier one (`IMAD`), 64 "lanes" per clock per unit each. SHA-512 and Keccak consist of shifts and logic, so the integer pipe is 99% busy while the other one is nearly idle. Hence the rules found with microbenchmarks:
- a plain 32-bit addition can go through either pipe, but under dense load it takes clocks away from the integer one;
- a 64-bit addition (`IADD.64`) and wide multiplications (`IMAD.WIDE`, `IMAD.HI`) occupy both pipes at once;
- the multiply-add `x*1 + y` uses only the second pipe.

**Seed phrases:**
- `sha512_gen.py` generates SHA-512 code and folds the fixed padding into constants. On Blackwell, two round-0 sums are precomputed for each of the ipad and opad states. Rounds 1–3 add their constants inside the loop. The fallback can precompute those three sums as well.
- 64-bit additions are split into "low half with carry" + "high half on the multiplier" (`add_x`). This takes a third of their load off the integer pipe: **+9%** for PBKDF2 (818 → 891 thousand/s). Moving shifts and rotations to the multiplier was tried in several variants and is slower everywhere, because wide multiplications occupy the integer pipe as well.
- BIP32 uses a fixed-base table. On Blackwell the default window is 19 bits (about 416 MiB). When less than 2 GiB is free the engine selects 16 bits (64 MiB). A product tree shares one inversion per block.
- For multiple addresses the path down to `m/44'/coin'/0'/0` is computed once. Each child costs one HMAC and one multiplication by G. Blackwell processes groups of up to 20 addresses.

**Private keys:**
- Each thread walks consecutive keys. Points C+jG and C−jG share the same denominator. One inversion serves 513 points including the centre on Blackwell.
- **The secp256k1 endomorphism**: from the point `(x, y)` of a key `k`, with no new point operations, come `(β·x, y)`, `(β²·x, y)` and three points with `−y` — the public keys of `λ·k`, `λ²·k` and their negations. One field multiplication gives five more addresses, and curve arithmetic takes ~7% of the time instead of 36%.
- Field arithmetic uses explicit PTX carry chains. The Blackwell configuration exploits square symmetry and separate multiply-add chains for even and odd columns.
- Keccak is unrolled in registers. In the last round only the 3 lanes the address is taken from are computed. It is now ~90% of the time and it is bound by the integer pipe: one Keccak per key is the limit.
- A level-zero filter: two bitmaps over the first and the last 16 bits of an address reject a key in a few instructions however many rules there are (8 rules used to slow the search down by 30%). Exact prefilters and string building run only for what passes the maps.
- **TRON endings**. A fixed ending of k ≥ 6 characters permits testing whether any 32-bit checksum fits the residue modulo 58ᵏ. About 11.3% of candidates pass at k=6 and 0.2% at k=7. In key mode on Blackwell full warps collect candidates in groups of 32 for SHA256d and Base58. Any remaining candidates are processed before exit.
- Finds are reported by a separate function outside the loops. NVIDIA's compiler puts a `YIELD` instruction next to an atomic operation, and a `YIELD` executed by part of a warp's threads parks the whole warp for a long time: with an atomic counter inside the loop over the rules, four rules with rare matches ran 5 times slower.

Both modes use two CUDA streams with double buffering.

On Blackwell a single SHA-512 loop alternates the inner and outer HMAC contexts. The first-address case has a dedicated BIP32 kernel. When seed hits queue up, up to four CPU workers re-derive the wallets. One writer preserves their order. Very frequent matches can still overflow buffers, so monitor the dropped report count.

On the RTX 5070 Ti, BIP39 reads the HMAC contexts from shared memory. The private-key Keccak kernel uses separate even and odd bit planes. See the [third benchmark series](docs/performance/round3.md) for single-address rates and seven key search cases. Run `python app/benchmark_sustained.py --csv sustained.csv` from the project root using a new CSV filename.

The Blackwell settings measured on an RTX 5070 Ti are grouped in `gpu_engine.ARCH_OPTIONS`. CPU verification uses a separate in-memory table independently computed from G.

## Security

- **Entropy.** In seed-phrase mode every phrase gets 256 bits straight from the operating system's cryptographic RNG (`os.urandom`; BCryptGenRandom on Windows). In key mode every GPU thread gets a fresh 256-bit base key from the same RNG for every batch. No 32-bit seeds as in the vulnerable original profanity.
- **Related keys.** Inside one chain the keys are related in known ways: neighbours differ by a small number, and the variants of one point by the factor `λ` or the sign. Knowing one, the others can be found. So at most one key of each chain is saved and the rest are dropped (the "related keys skipped" counter). The saved key itself is no weaker than a random one: its base key is 256 bits from the RNG.
- **Several addresses per phrase.** All accounts of one phrase belong to its owner anyway, so relatedness is not an issue here. Just remember that the phrase opens all of its accounts, not only the one found.
- **Double check.** Every find is derived again on the CPU by an independent implementation (`crypto_ref.py`, Python + hashlib) — from the phrase and the account number, or from the key. It is checked against the BIP39 test vectors and against addresses of MetaMask, Hardhat (accounts #0–2) and TronLink. If the address differs from the GPU's, the find is not saved and a "mismatches" counter appears in the interface.
- The server listens on `127.0.0.1` only and rejects foreign `Host` (DNS rebinding) and `Origin` (CSRF) headers and POST requests that are not JSON.
- Finds are stored in **plain text** in `found/found.jsonl`: keep that file as you would keep a seed phrase. The `found/` folder is listed in `.gitignore`: never commit or share it.
- Before using a wallet, import the phrase or the key into a wallet app and make sure the address matches.
- Vanity addresses are a favourite target of "address poisoning": scammers generate a similar address with the same first and last characters. Always compare the whole address.

## Files

```
run.bat                 launcher
app/server.py           web server (stdlib) + API
app/search.py           the search loop (both modes), verification and saving of finds
app/patterns.py         rules, scoring (a mirror of the GPU), odds, prefilters, level-zero maps, the TRON ending test,
                        texts in Russian and English
app/gpu_engine.py       building and launching the CUDA kernels, the cache, per-architecture settings
app/cuda.py             ctypes bindings for the CUDA Driver API + NVRTC
app/sha512_gen.py       generator of the SHA-512 for PBKDF2
app/fe_gen.py           generator of the secp256k1 field arithmetic (carry chains)
app/kernels/seed.cu     PBKDF2: entropy -> phrase -> seed
app/kernels/derive.cu   BIP32 -> addresses of accounts 0..N-1 (phrase mode)
app/kernels/keysearch.cu  the private-key search
app/kernels/key_keccak.cuh  even/odd bit planes for private-key Keccak
app/kernels/address.cuh   Keccak of the address, ETH/TRON, filters, scoring (shared)
app/kernels/field.cuh     the secp256k1 field: the common part and a reference version in C
app/kernels/*.cuh       secp256k1, keccak, sha2
app/crypto_ref.py       reference CPU implementation + self-test
web/                    the interface (i18n.js holds its texts in both languages)
found/found.jsonl       the wallets found (created at run time, never part of the repository)
```

Run tests from `app/` with the project Python, for example `..\.venv\Scripts\python test_match.py`.

- `test_patterns.py`, `test_cpu.py` and `test_verifier.py` cover rule handling, the CPU reference and record ordering.
- `test_field.py`, `test_gpu.py` and `test_keys.py` compare field arithmetic, seeds, addresses and all six key variants against the CPU.
- `test_match.py`, `test_fast_paths.py`, `test_seed_edges.py` and `test_key_planes.py` cover filtering, mnemonic lengths, partial blocks and both Keccak implementations.
- `test_search.py` and `test_keymode.py` run end-to-end searches and write test wallets to `found/test_found.jsonl`. The latter prints mismatch counts and partial test keys. Keep its output private.

Benchmarks: `throughput.py` (end-to-end speed of both modes), `bench.py`, `bench_derive.py`, `bench_keys.py`, `microbench.py`, `sass_stats.py` (the last one needs `pip install nvidia-cuda-cuobjdump nvidia-cuda-nvdisasm`).

## License

[MIT](LICENSE). The software is provided as is, without warranty of any kind: you alone are responsible for the wallets you create with it and for keeping their phrases and keys safe.
