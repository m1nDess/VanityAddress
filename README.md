# Vanity Address

**English** | [Русский](README.ru.md)

Generate vanity addresses for Ethereum and TRON on your GPU with a local web interface in English and Russian.

**Throughput on a stock RTX 5070 Ti** · 14 December 2026

| Mode | Settings | Ethereum | TRON |
|---|---|---:|---:|
| **Seed phrases** | BIP39, 24 words, no passphrase, one address per phrase | **969,468** phrases/s | **974,099** phrases/s |
| **Private keys** | Prefix search, counting all key candidates checked | **2.649** billion keys/s | **2.693** billion keys/s |

Each [continuous prefix search](docs/performance/r3-continuous.csv) ran for over a minute per network and mode (`deadbeef` for ETH, `TRXXXXX` for TRON). Rates cover the full run, including OS randomness, address derivation, filtering and hit retrieval. Compilation, CPU re-verification and disk writes are excluded.

With [100 addresses per phrase](#addresses-per-phrase), a separate series of shorter tests reached a median of **66.74 million addresses/s for ETH** and **67.67 million for TRON**.

In a [paired comparison with `77560b5`](docs/performance/r3-original.csv), median throughput rose by 6.84% for ETH and 6.73% for TRON at one address per phrase. Private-key prefix searches gained 2.74% and 1.59%, respectively.

[Experiment log (Russian)](docs/performance/experiments.md) · [Method and results (Russian)](docs/performance/round3.md) · [BIP39 tests (Russian)](docs/performance/bip39.md) · [GPU data](docs/performance/gpu.csv) · [CPU data](docs/performance/cpu.txt)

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

The default is the first address at `m/44'/60'/0'/0/0` for ETH or `m/44'/195'/0'/0/0` for TRON. You can check up to 100 addresses per phrase. They share the result of the same 2,048 PBKDF2-HMAC-SHA512 iterations. Increasing N increases address throughput. Divide the address rate by N to get phrases per second.

| Addresses per phrase (N) | ETH, million addresses/s | ETH speedup | TRON, million addresses/s | TRON speedup |
|---:|---:|---:|---:|---:|
| 1 | 0.969 | ×1 | 0.998 | ×1 |
| 5 | 4.71 | ×4.9 | 4.75 | ×4.8 |
| 10 | 9.19 | ×9.5 | 9.27 | ×9.3 |
| 20 | 17.91 | ×18.5 | 18.10 | ×18.1 |
| 50 | 40.64 | ×42.0 | 39.64 | ×39.7 |
| 100 | 66.74 | ×68.9 | 67.67 | ×67.8 |

These are medians of five runs per setting using [bench_compare.py](app/bench_compare.py) at `35dc419`. Each run measured ten batches of 107,520 phrases after two warm-up batches. Speedups use N=1 from the same series for each network. These shorter tests can give different N=1 medians from the continuous rates above.

What it means in practice:
- The address found is not necessarily the first account of the phrase. Every find shows its path (`m/44'/60'/0'/0/7`) and account number (#8).
- **MetaMask** and **TronLink** create further accounts of one phrase in exactly this way: they increase the last index of the path. After importing the phrase press "Add account" until the right number appears. That is 10 clicks on average at N=20 and 50 at N=100.
- Wallets that show only one address per phrase (Trust Wallet) will not see such an account: keep 1 for them, or import the private key of the find.
- Both modes save the private key as 64 hexadecimal digits. You can import it directly into MetaMask or TronLink.

## Speed and expected time

The estimated mean time to the first match is `1 / (p × R)`, where `p` is the match probability per address and `R` is the address rate per second. Individual searches can take much longer or finish sooner. Reporting a hit also depends on when its batch completes.

ETH lengths exclude `0x` and ignore case. TRON prefix lengths exclude the mandatory `T`. The estimates use case-sensitive prefixes such as `TRXXX…`. For `T9…` and `TZ…`, the remaining characters can change the odds.

**Seed phrases.** Estimates use continuous throughput for N=1 and the medians above for N=20 and N=100. Suffix estimates assume the same throughput as prefixes.

| ETH, start or end | 5 chars | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| N=1 | 1.1 s | 17 s | 4.6 min | 1.2 h | 19.7 h | 13.1 d |
| N=20 | < 1 s | < 1 s | 15 s | 4 min | 1.1 h | 17.1 h |
| N=100 | < 1 s | < 1 s | 4 s | 1.1 min | 17 min | 4.6 h |

| TRON | 5 chars | 6 | 7 |
|---|---|---|---|
| Prefix, N=1 | 4.5 min | 4.4 h | 10.6 d |
| Prefix, N=20 | 15 s | 14 min | 13.6 h |
| Prefix, N=100 | 3.9 s | 3.8 min | 3.6 h |
| Suffix, N=1 | 11 min | 10.9 h | 26.2 d |
| Suffix, N=20 | 36 s | 35 min | 1.4 d |
| Suffix, N=100 | 9.7 s | 9.4 min | 9.1 h |

**Private keys.** Prefix estimates use continuous rates. Suffix estimates use medians of five ten-batch runs. ETH reached 2.565 billion keys/s for `deadbeef`. TRON reached 2.616 / 2.581 / 2.567 billion keys/s for suffixes of 7, 8 and 9 `X` characters, respectively. [Compare other rules](docs/performance/r3-keypairs.csv).

| ETH | 7 chars | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|
| Prefix | < 1 s | 1.6 s | 26 s | 6.9 min | 1.8 h | 1.2 d |
| Suffix | < 1 s | 1.7 s | 27 s | 7.1 min | 1.9 h | 1.3 d |

| TRON | 7 chars | 8 | 9 |
|---|---|---|---|
| Prefix | 5.5 min | 5.3 h | 12.8 d |
| Suffix | 14 min | 13.8 h | 33.5 d |

### What makes it fast (measured with `app/bench*.py`, `app/throughput.py`, `app/microbench.py`)

In [RTX 5070 Ti microbenchmarks](app/microbench.py), shifts (`SHF`) and logic (`LOP3`) competed for the same integer pipeline. Some SHA-512 additions could use the multiply pipeline (`IMAD`).

**Seed phrases:**
- `sha512_gen.py` generates SHA-512 code and folds the fixed padding into constants. On Blackwell, two round-0 sums are precomputed for each of the ipad and opad states. Rounds 1–3 add their constants inside the loop. The fallback can precompute those three sums as well.
- `add_x` adds the low halves of 64-bit words with carry and uses `IMAD` for the high halves. In [stage timings](docs/performance/r3-probes.csv) for 179,200 phrases, BIP39 took a median of 186.6 ms and deriving and checking the first address took 3.5 ms.
- BIP32 uses a fixed-base table. On Blackwell the default window is 19 bits (about 416 MiB). When less than 2 GiB is free the engine selects 16 bits (64 MiB). A product tree shares one inversion per block.
- For multiple addresses the path down to `m/44'/coin'/0'/0` is computed once. Each child costs one HMAC and one multiplication by G. Blackwell processes groups of up to 20 addresses.

**Private keys:**
- Each thread walks consecutive keys. Points C+jG and C−jG share the same denominator. One inversion serves 513 points including the centre on Blackwell.
- The secp256k1 endomorphism gives six distinct key candidates per point for one extra field multiplication. Throughput counts all checked candidates. At most one key is saved per chain.
- Field arithmetic uses explicit PTX carry chains. The Blackwell configuration exploits square symmetry and separate multiply-add chains for even and odd columns.
- Keccak runs all 24 rounds. The final round only needs the three lanes containing the address.
- Two bitmaps filter the first and last 16 address bits. TRON suffixes also have a modular test.
- **TRON endings**. A fixed ending of k ≥ 6 characters permits testing whether any 32-bit checksum fits the residue modulo 58ᵏ. About 11.3% of candidates pass at k=6 and 0.2% at k=7. In key mode on Blackwell full warps collect candidates in groups of 32 for SHA256d and Base58. Any remaining candidates are processed before exit.
- A separate function reports hits after the rules have been scored, keeping the atomic operation outside the rule loop.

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
