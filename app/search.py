"""Search controller: feeds the GPU with OS-random entropy, collects hits, verifies them on the CPU
and stores verified wallets.

Two modes: "seed" (BIP39 24-word phrase -> BIP44 addresses, ~0.87 M phrases/s) and "key" (raw private
keys, ~2.4 G/s). In seed mode the first `addresses` accounts of every phrase are checked
(m/44'/coin'/0'/0/0 .. addresses-1); a phrase costs 2048 PBKDF2 rounds, an extra address almost nothing.
In key mode every GPU thread walks a contiguous range around its own random 256-bit base key; at most
one key per range is kept, so no two saved keys are related by a known factor or offset."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
import queue
import threading
import time
import traceback

import crypto_ref as ref
import patterns
from gpu_engine import GpuEngine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOUND_PATH = os.path.join(ROOT, "found", "found.jsonl")

INTENSITY = {  # target GPU time per batch (s): shorter keeps the desktop smoother
    "low": 0.08, "normal": 0.2, "high": 0.5,
}
MAX_BATCH_SECONDS = max(INTENSITY.values())
MODES = ("seed", "key")
RATE_GUESS = {"seed": 8e5, "key": 2.2e9}   # phrases/s, keys/s: sizes the first batches only
MAX_ADDRESSES = 100                        # seed mode: accounts checked per phrase (UI limit)
MAX_STOP_AFTER = 1000                      # auto-stop: at most this many wallets per search
VERIFY_QUEUE = 512
VERIFY_WORKERS = min(4, os.cpu_count() or 1)
VERIFY_BATCH = 32


class Store:
    def __init__(self, path=FOUND_PATH):
        self.path = path
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def append(self, rec):
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load(self):
        out = []
        if os.path.exists(self.path):
            with self.lock, open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            out.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        return out


class Searcher:
    def __init__(self, store: Store, engine_options=None):
        self.store = store
        self.engine_options = engine_options
        self.engine = None
        self.state = "init"          # init -> compiling -> idle <-> running ; error
        self.error = None
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self._closing = False
        self.thread = None
        self.session = None
        self.verify_q = queue.Queue(VERIFY_QUEUE)
        self.results = store.load()
        threading.Thread(target=self._verifier, daemon=True).start()

    # ------------------------------------------------------------ engine
    def init_engine(self):
        self.state = "compiling"
        try:
            ref.self_test()
            self.engine = GpuEngine(options=self.engine_options)
            wave = self.engine.wave_size()
            max_n = int(MAX_BATCH_SECONDS * 1.2e6 // wave + 1) * wave
            self.engine.alloc(max_n, nsets=2)
            self.state = "idle"
        except Exception as e:  # noqa: BLE001 - shown in the UI
            self.state = "error"
            self.error = f"{e}\n{traceback.format_exc()}"

    def gpu_info(self):
        return self.engine.info() if self.engine else None

    # ------------------------------------------------------------ control
    def validate(self, cfg):
        """(network, rules) of a request; its `lang` ("ru" / "en") is the language of the error messages."""
        lang = patterns.lang_of(cfg.get("lang"))
        tr = lambda ru, en: en if lang == "en" else ru   # noqa: E731
        network = cfg.get("network")
        if network not in ("eth", "tron"):
            raise patterns.RuleError(tr("сеть должна быть eth или tron", "network must be eth or tron"))
        specs = cfg.get("rules") or []
        if not specs:
            raise patterns.RuleError(tr("добавьте хотя бы одно правило", "add at least one rule"))
        if len(specs) > patterns.MAX_RULES:
            raise patterns.RuleError(tr(f"не больше {patterns.MAX_RULES} правил", f"no more than {patterns.MAX_RULES} rules"))
        rules = [patterns.parse_rule(s, network, lang) for s in specs]
        for r in rules:
            if patterns.probability(r, network) == 0:
                raise patterns.RuleError(patterns.describe(r, network, lang)
                                         + tr(": такой адрес невозможен", ": such an address is impossible"))
        return network, rules

    def estimate(self, cfg):
        network, rules = self.validate(cfg)
        lang = patterns.lang_of(cfg.get("lang"))
        rate = self.session["rate"] if self.session and self.session.get("rate") else None
        out = []
        for r in rules:
            p = patterns.probability(r, network)
            out.append({"desc": patterns.describe(r, network, lang), "min": r["min"], "len": r["len"], "p": p,
                        "expected": (1 / p) if p else None,
                        "eta_s": (1 / (p * rate)) if p and rate else None})
        return out

    def start(self, cfg):
        lang = patterns.lang_of(cfg.get("lang"))    # of the error messages and of the rule names saved with the finds
        tr = lambda ru, en: en if lang == "en" else ru   # noqa: E731
        with self.lock:
            if self._closing:
                raise RuntimeError(tr("приложение завершает работу", "application is shutting down"))
            if self.state != "idle":
                raise RuntimeError(tr(f"нельзя запустить: состояние {self.state}", f"cannot start: the state is {self.state}"))
            network, rules = self.validate(cfg)
            intensity = cfg.get("intensity", "normal")
            if intensity not in INTENSITY:
                intensity = "normal"
            mode = cfg.get("mode", "seed")
            if mode not in MODES:
                raise patterns.RuleError(tr("режим должен быть seed или key", "mode must be seed or key"))
            naddr = 1
            if mode == "seed":
                try:
                    naddr = int(cfg.get("addresses") or 1)
                except (TypeError, ValueError):
                    raise patterns.RuleError(tr("число адресов на фразу должно быть целым",
                                                "the number of addresses per phrase must be an integer"))
                if not 1 <= naddr <= MAX_ADDRESSES:
                    raise patterns.RuleError(tr(f"адресов на фразу: от 1 до {MAX_ADDRESSES}",
                                                f"addresses per phrase: from 1 to {MAX_ADDRESSES}"))
            try:    # stop by itself after this many saved wallets (0 = search until stopped)
                stop_after = int(cfg.get("stop_after") or 0)
            except (TypeError, ValueError):
                raise patterns.RuleError(tr("число находок для автостопа должно быть целым",
                                            "the number of finds for auto-stop must be an integer"))
            if not 0 <= stop_after <= MAX_STOP_AFTER:
                raise patterns.RuleError(tr(f"автостоп: от 1 до {MAX_STOP_AFTER} находок",
                                            f"auto-stop: from 1 to {MAX_STOP_AFTER} finds"))
            self.session = {
                "lang": lang,
                "mode": mode, "network": network, "rules": rules, "intensity": intensity, "related_skipped": 0,
                "naddr": naddr, "stop_after": stop_after, "stop_reason": None, "after_stop": 0,
                "best": [0] * len(rules), "hits": [0] * len(rules),
                "started": time.time(), "ended": None, "checked": 0, "rate": 0.0, "batch": 0,
                "dropped": 0, "mismatch": 0, "found": 0, "gpu_reports": 0,
            }
            self.stop_evt.clear()
            self.state = "running"
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def stop(self, *, shutdown=False):
        with self.lock:
            if shutdown:
                self._closing = True
            self.stop_evt.set()
            t = self.thread
        # Only the producer can set idle. A timeout must not let a new
        # session reuse its GPU buffers while it still drains a batch.
        if t:
            t.join(timeout=None if shutdown else 10)
        if shutdown:
            self.verify_q.join()

    # ------------------------------------------------------------ loop
    def _thresholds(self):
        s = self.session
        return [patterns.threshold(r, b) for r, b in zip(s["rules"], s["best"])]

    def _push_rules(self):
        s = self.session
        thr = self._thresholds()
        packed = [patterns.pack(r, t) for r, t in zip(s["rules"], thr)]
        pfs = [patterns.prefilter(r, s["network"], t) for r, t in zip(s["rules"], thr)]
        self.engine.set_rules(packed, patterns.need_checksum(s["rules"], s["network"]), patterns.pack_filters(pfs))

    def _batch_size(self):
        s = self.session
        rate = s["rate"] or RATE_GUESS[s["mode"]] * s["naddr"]      # addresses (or keys) per second
        target = rate * INTENSITY[s["intensity"]]
        if s["mode"] == "key":   # batches per thread chain (each batch = keys_per_batch keys per thread)
            per_round = self.engine.key_threads() * self.engine.keys_per_batch
            return max(1, min(int(target / per_round + 0.5), self.engine.key_batch_limit(len(s["rules"]))))
        wave = self.engine.wave_size()   # seed phrases per batch
        n = int(target / s["naddr"] / wave + 0.5) * wave
        return max(wave, min(n, self.engine.batch))

    def _run(self):
        s = self.session
        eng = self.engine
        try:
            eng.dev.make_current()
            self._push_rules()
            inflight = []
            nxt = 0
            window = [(time.perf_counter(), 0)]   # (time, checked) samples for the speed readout
            while not self.stop_evt.is_set() or inflight:
                # keep two batches queued on the GPU
                while len(inflight) < 2 and not self.stop_evt.is_set():
                    n = self._batch_size()
                    if s["mode"] == "key":
                        eng.launch_keys(nxt, os.urandom(32 * eng.key_threads()), s["network"], n)
                    else:
                        eng.launch(nxt, os.urandom(32 * n), s["network"], n=n, naddr=s["naddr"])
                    inflight.append(nxt)
                    nxt ^= 1
                if not inflight:
                    break
                si = inflight.pop(0)
                entropy, hits, cnt = eng.collect(si)
                n = eng.sets[si]["n"]
                now = time.perf_counter()
                s["checked"] += n
                s["batch"] = n
                window.append((now, s["checked"]))
                while len(window) > 2 and now - window[1][0] > 5.0:
                    window.pop(0)
                if now - window[0][0] > 0.5:
                    s["rate"] = (s["checked"] - window[0][1]) / (now - window[0][0])
                if cnt:
                    self._handle_hits(entropy, hits, cnt)
        except Exception as e:  # noqa: BLE001
            s["ended"] = time.time()
            self.error = f"{e}\n{traceback.format_exc()}"
            with self.lock:
                self.state = "error"
            return
        s["ended"] = time.time()    # freezes the session clock and the "checked" counter in the UI
        with self.lock:
            if self.state == "running":
                self.state = "idle"

    def _handle_hits(self, entropy, hits, cnt):
        s = self.session
        s["gpu_reports"] += cnt
        if cnt > len(hits):
            s["dropped"] += cnt - len(hits)
        by_rule = {}
        lanes = len(entropy) // 32
        per_lane = s["batch"] // lanes if lanes else 0
        for gid, ri, sc, off in hits:
            # A corrupt index must never turn an empty slice into a key.
            if not (0 <= gid < lanes and 0 <= off < per_lane and 0 <= ri < len(s["rules"])):
                s["mismatch"] += 1
                continue
            by_rule.setdefault(ri, []).append((sc, gid, off))
        used = set()   # key mode: thread chains already used in this batch
        changed = False
        for ri, lst in by_rule.items():
            rule = s["rules"][ri]
            lst.sort(reverse=True)
            if s["mode"] == "key":
                # keys of one chain differ by a small offset: knowing one would reveal the others
                fresh = [h for h in lst if h[1] not in used]
                s["related_skipped"] += len(lst) - len(fresh)
                lst = fresh
                if not lst:
                    continue
            if rule["mode"] == "improve":
                if lst[0][0] <= s["best"][ri]:
                    continue
                s["best"][ri] = lst[0][0]
                changed = True
                pick = lst[:1]
            else:
                pick = lst
                if lst[0][0] > s["best"][ri]:
                    s["best"][ri] = lst[0][0]
            for sc, gid, off in pick:
                if s["mode"] == "key":
                    if gid in used:
                        s["related_skipped"] += 1
                        continue
                    used.add(gid)
                    secret = ("key", self.engine.key_of(entropy, gid, off))
                else:   # seed mode: `off` is the account index of the address
                    secret = ("seed", (bytes(entropy[gid * 32:(gid + 1) * 32]), off))
                try:
                    self.verify_q.put_nowait((s, secret, ri, sc))
                except queue.Full:
                    s["dropped"] += 1
        if changed:
            self._push_rules()

    # ------------------------------------------------------------ verification
    def _verifier(self):
        # OpenSSL releases the GIL during PBKDF2. Start workers lazily, only
        # for queued seed hits. Never delay a single hit to fill a batch.
        with ThreadPoolExecutor(max_workers=VERIFY_WORKERS, thread_name_prefix="bip39") as pool:
            while True:
                job = self.verify_q.get()
                s, (kind, _), _, _ = job
                left = s["stop_after"] - s["found"] if s["stop_after"] else VERIFY_BATCH
                if kind != "seed" or left <= 1 or VERIFY_WORKERS == 1 or self.verify_q.empty():
                    self._verify_one(job)
                else:
                    self._verify_batch(pool, job, min(VERIFY_BATCH, left))

    def _verify_batch(self, pool, first, limit):
        # Bound outstanding work independently of the size of the hit queue.
        # Jobs can straddle two searches, so always use the job's own session.
        jobs = [first]
        for _ in range(limit - 1):
            try:
                jobs.append(self.verify_q.get_nowait())
            except queue.Empty:
                break
        pending = []
        for s, (kind, secret), _, _ in jobs:
            future = None
            if kind == "seed" and (not s["stop_after"] or s["found"] < s["stop_after"]):
                try:
                    future = pool.submit(ref.wallet_from_entropy, secret[0], s["network"], secret[1])
                except RuntimeError:
                    # A worker could not start. _verify_one can still derive
                    # this job synchronously and keep the writer alive.
                    pass
            pending.append(future)
        # One writer rechecks score and stop_after, then commits in FIFO order.
        for job, future in zip(jobs, pending):
            self._verify_one(job, future)

    def _verify_one(self, job, future=None):
        s, (kind, secret), ri, gpu_score = job
        try:
            if s["stop_after"] and s["found"] >= s["stop_after"]:
                s["after_stop"] += 1      # the search already has what it was asked for
                return
            rule = s["rules"][ri]
            if future is not None:
                w = future.result()
            elif kind == "key":
                w = ref.wallet_from_privkey(secret, s["network"])
            else:
                w = ref.wallet_from_entropy(secret[0], s["network"], secret[1])
            sc, spans = patterns.score(rule, w["address"], s["network"])
            if sc != gpu_score:
                s["mismatch"] += 1
                return
            rec = {
                "time": datetime.datetime.now().isoformat(timespec="seconds"),
                "kind": kind, "network": s["network"], "address": w["address"], "mnemonic": w["mnemonic"],
                "private_key": w["private_key"], "path": w["path"], "index": w.get("index"),
                "rule": patterns.describe(rule, s["network"], s["lang"]), "score": sc, "spans": spans,
                "rule_def": patterns.rule_def(rule),    # lets the UI name the rule in the other language too
            }
            self.store.append(rec)
            with self.lock:
                self.results.append(rec)
            s["hits"][ri] += 1
            s["found"] += 1
            if s["stop_after"] and s["found"] >= s["stop_after"]:
                s["stop_reason"] = "found"
                with self.lock:     # start() swaps the session under the same lock
                    if s is self.session:
                        self.stop_evt.set()
        except Exception:  # noqa: BLE001
            s["mismatch"] += 1
            traceback.print_exc()
        finally:
            self.verify_q.task_done()

    # ------------------------------------------------------------ status
    def results_since(self, since, lang=None):
        """The found wallets from number `since` on, their rules named in `lang` (see patterns.record_for)."""
        with self.lock:
            recs = self.results[since:]
        return [patterns.record_for(r, patterns.lang_of(lang)) for r in recs]

    def status(self, lang=None):
        """`lang`: the language of the rule names; by default the one the search was started in."""
        st = {"state": self.state, "error": self.error, "gpu": self.gpu_info(), "results": len(self.results),
              "found_path": FOUND_PATH}
        s = self.session
        if s:
            lang = patterns.lang_of(lang) if lang else s["lang"]
            rate = s["rate"]
            rules = []
            for r, best, hits, thr in zip(s["rules"], s["best"], s["hits"], self._thresholds()):
                p = patterns.probability(r, s["network"], thr)
                rules.append({"desc": patterns.describe(r, s["network"], lang), "type": r["type"], "len": r["len"],
                              "mode": r["mode"], "min": r["min"],
                              "best": best, "hits": hits, "next": thr, "p_next": p,
                              "eta_next_s": (1 / (p * rate)) if p and rate else None})
            st["session"] = {
                "mode": s["mode"], "related_skipped": s["related_skipped"], "network": s["network"], "intensity": s["intensity"], "rate": rate, "checked": s["checked"],
                "addresses": s["naddr"], "stop_after": s["stop_after"], "stop_reason": s["stop_reason"],
                "after_stop": s["after_stop"],
                "elapsed": (s["ended"] or time.time()) - s["started"], "running": s["ended"] is None,
                "batch": s["batch"], "dropped": s["dropped"],
                "mismatch": s["mismatch"], "found": s["found"], "rules": rules,
                "queue": self.verify_q.unfinished_tasks,  # includes the active group
            }
        return st
