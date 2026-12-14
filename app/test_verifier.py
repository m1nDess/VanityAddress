"""CPU-only regression test for Searcher's verification queue. Run python -B test_verifier.py."""
import hashlib
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import crypto_ref as ref
import patterns


class MemoryStore:
    def __init__(self):
        self.records = []
        self.writers = set()
        self.stop_states = []

    def load(self):
        return []

    def append(self, rec):
        self.writers.add(threading.current_thread())
        self.stop_states.append(self.stop_evt.is_set())
        self.records.append(dict(rec))


def session(mode, net, limit=0):
    rules = [patterns.parse_rule(dict(type="run", position=pos, mode="collect", min=1), net)
             for pos in ("start", "end")]
    return dict(mode=mode, network=net, lang="en", rules=rules, hits=[0, 0], found=0,
                mismatch=0, stop_after=limit, after_stop=0, stop_reason=None)


def test_verifier():
    # Importing the real engine loads the CUDA driver even without init_engine().
    with patch.dict(sys.modules, gpu_engine=SimpleNamespace(GpuEngine=None)):
        from search import Searcher

    ready = threading.Event()

    class PausedSearcher(Searcher):
        def _verifier(self):
            ready.wait()
            super()._verifier()

    store = MemoryStore()
    worker = PausedSearcher(store)
    store.stop_evt = worker.stop_evt
    old, active = session("seed", "eth", 18), session("seed", "tron", 6)
    eth, tron = session("key", "eth"), session("key", "tron")
    worker.session = active
    fixtures = [hashlib.sha256(f"synthetic verifier {n}".encode()).digest() for n in range(2)]
    expected = []
    jobs = [old] * 20 + [eth, active, tron, old] * 15
    for i, s in enumerate(jobs):
        net, mode = s["network"], s["mode"]
        j = i if i < 20 else (i - 20) // 4
        ri = j % 2
        if mode == "seed":
            secret = (fixtures[(j // 3) % 2], (0, 99, 1)[j % 3])
            w = ref.wallet_from_entropy(secret[0], net, secret[1])
        else:
            secret = 1 + j % 5
            w = ref.wallet_from_privkey(secret, net)
        rule = s["rules"][ri]
        score, spans = patterns.score(rule, w["address"], net)
        worker.verify_q.put_nowait((s, (mode, secret), ri, score + (i == 5)))
        # An invalid report must not count towards the old session's limit.
        if i == 5 or (s is old and i > 18) or (s is active and j >= 6):
            continue
        expected.append(dict(w, kind=mode, index=w.get("index"), score=score, spans=spans,
                             rule=patterns.describe(rule, net, "en"), rule_def=patterns.rule_def(rule)))

    assert worker.verify_q.qsize() == 80
    ready.set()
    deadline = time.monotonic() + 15
    sessions = (old, active, eth, tron)
    while sum(s["found"] + s["after_stop"] + s["mismatch"] for s in sessions) < len(jobs):
        if time.monotonic() >= deadline:
            raise AssertionError("verifier timed out")
        time.sleep(0.005)

    assert [(s["found"], s["hits"], s["mismatch"], s["after_stop"], s["stop_reason"])
            for s in sessions] == [(18, [10, 8], 1, 16, "found"), (6, [3, 3], 0, 9, "found"),
                                    (15, [8, 7], 0, 0, None), (15, [8, 7], 0, 0, None)]
    # Only the active session may trigger stop, after its sixth stored hit (record 35).
    assert store.stop_states == [False] * 35 + [True] * 19 and worker.stop_evt.is_set()
    assert len(store.writers) == 1
    for records in (store.records, worker.results):
        assert len(records) == len(expected)
        for i, (rec, want) in enumerate(zip(records, expected)):
            if any(rec[k] != v for k, v in want.items()):
                raise AssertionError(f"wrong record or order at position {i}")


if __name__ == "__main__":
    test_verifier()
    print("OK: 80 synthetic reports, 4 sessions, 54 ordered records, one writer")
