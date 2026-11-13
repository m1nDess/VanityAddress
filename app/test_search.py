"""End-to-end engine test without the UI (seed-phrase mode): python test_search.py [seconds per case]

Runs the real search loop, then re-derives every saved wallet from its phrase and account index with the
CPU reference and checks that the GPU never disagreed with it."""
import sys
import time

import crypto_ref as ref
import search

CASES = [
    ("eth", 1, [{"type": "run", "position": "start"}, {"type": "pattern", "value": "abc", "position": "end"},
                {"type": "pattern", "value": "BeEf", "position": "any", "case_sensitive": True}]),
    ("eth", 20, [{"type": "pattern", "value": "abcd", "position": "start"},
                 {"type": "pattern", "value": "1234", "position": "end"}]),
    ("tron", 1, [{"type": "run", "position": "any", "min": 3},
                 {"type": "pattern", "value": "TX", "position": "start", "min": 2}]),
    ("tron", 10, [{"type": "pattern", "value": "TXY", "position": "start"},
                  {"type": "run", "position": "start", "min": 3}]),
]


def main(seconds=8):
    store = search.Store(search.FOUND_PATH.replace("found.jsonl", "test_found.jsonl"))
    s = search.Searcher(store)
    s.init_engine()
    print("engine:", s.state, s.gpu_info(), s.error or "")
    ok = s.state == "idle"
    for net, naddr, rules in CASES:
        first = len(s.results)
        s.start({"network": net, "rules": rules, "intensity": "normal", "addresses": naddr})
        time.sleep(seconds)
        s.stop()
        while s.verify_q.qsize():
            time.sleep(0.5)
        time.sleep(1.0)
        st = s.status()["session"]
        recs = s.results[first:]
        bad = 0
        for r in recs:
            w = ref.wallet_from_mnemonic(r["mnemonic"], net, r["index"])
            bad += w["address"] != r["address"] or w["private_key"] != r["private_key"] or r["path"] != ref.path_str(net, r["index"])
        idx = sorted({r["index"] for r in recs})
        print(f"[{net} x{naddr}] rate {st['rate']:,.0f} addr/s ({st['rate'] / naddr:,.0f} phrases/s) checked {st['checked']:,} "
              f"found {st['found']} dropped {st['dropped']} mismatch {st['mismatch']} wrong records {bad}  "
              f"account indexes seen: {idx[:6]}{'...' if len(idx) > 6 else ''} max {max(idx) if idx else '-'}")
        for r in st["rules"]:
            print("   ", r["desc"], "best", r["best"], "hits", r["hits"])
        ok &= st["mismatch"] == 0 and bad == 0 and (not idx or max(idx) < naddr) and s.state == "idle"
    for rec in s.results[-3:]:
        print(rec["address"], rec["path"], rec["rule"], rec["score"])
    ok &= check_autostop(s)
    ok &= check_patterns(s)
    print("ALL OK" if ok else "FAILED")
    return ok


def check_patterns(s):
    """A pattern has no modes: whatever mode it is sent with, every match is saved and the search goes on
    after the first one until somebody stops it. "Anywhere" needs the whole pattern, whatever `min` says."""
    first = len(s.results)
    s.start({"mode": "seed", "network": "eth", "addresses": 10, "intensity": "low",
             "rules": [{"type": "pattern", "value": "abcde", "position": "start", "mode": "improve"},
                       {"type": "pattern", "value": "c0ffee", "position": "any", "mode": "improve", "min": 2}]})
    deadline = time.time() + 60
    while time.time() < deadline and min(r["hits"] for r in s.status()["session"]["rules"]) < 3:
        time.sleep(0.2)
    running = s.state == "running"      # several full matches of each pattern, and it is still searching
    s.stop()
    while s.verify_q.qsize():
        time.sleep(0.2)
    time.sleep(0.5)
    st = s.status()["session"]
    recs = s.results[first:]
    rules = st["rules"]
    by_rule = [[r for r in recs if r["rule"] == rule["desc"]] for rule in rules]
    saved_ok = (all(r["score"] == 5 and r["address"][2:7].lower() == "abcde" for r in by_rule[0])
                and all(r["score"] == 6 and "c0ffee" in r["address"][2:].lower() for r in by_rule[1]))
    good = (running and s.state == "idle" and st["stop_reason"] is None and st["mismatch"] == 0 and saved_ok
            and [r["mode"] for r in rules] == ["collect", "collect"]
            and [(r["min"], r["next"]) for r in rules] == [(5, 5), (6, 6)]
            and all(r["hits"] >= 3 and r["hits"] == len(b) and r["p_next"] > 0 for r, b in zip(rules, by_rule))
            and st["found"] == len(recs) == sum(r["hits"] for r in rules))
    print(f"[patterns keep saving] hits per rule {[r['hits'] for r in rules]}, modes {[r['mode'] for r in rules]}, "
          f"thresholds {[r['next'] for r in rules]}, still running before the stop: {running}: {'ok' if good else 'WRONG'}")
    return good


def check_autostop(s):
    """Auto-stop: the search ends by itself after exactly N saved wallets, and its clock stops with it
    (also after a manual stop). The rule is a run of a character set, so that path is exercised too."""
    good = True
    for mode, n_stop in (("seed", 3), ("key", 2), ("seed", 0)):
        first = len(s.results)
        s.start({"mode": mode, "network": "eth", "addresses": 10, "stop_after": n_stop, "intensity": "low",
                 "rules": [{"type": "run", "value": "8B", "position": "start", "min": 4, "mode": "collect"}]})
        if n_stop:
            deadline = time.time() + 60
            while s.state == "running" and time.time() < deadline:
                time.sleep(0.2)
        else:               # no auto-stop: it must still be running, then stop by hand
            time.sleep(2.5)
            good &= s.state == "running"
            s.stop()
        while s.verify_q.qsize():
            time.sleep(0.2)
        time.sleep(0.5)
        st = s.status()["session"]
        e1 = st["elapsed"]
        time.sleep(1.2)
        st = s.status()["session"]
        recs = s.results[first:]
        scores_ok = all(r["score"] >= 4 and set(r["address"][2:2 + r["score"]].lower()) <= set("8b") for r in recs)
        this = (s.state == "idle" and not st["running"] and st["elapsed"] == e1 and st["mismatch"] == 0 and scores_ok
                and (st["found"] == n_stop == len(recs) and st["stop_reason"] == "found" if n_stop
                     else st["stop_reason"] is None and st["found"] == len(recs) > 0))
        print(f"[auto-stop {mode}, after {n_stop or 'never'}] state {s.state}, found {st['found']}, reason {st['stop_reason']}, "
              f"not saved after the stop {st['after_stop']}, clock {e1:.2f}s -> {st['elapsed']:.2f}s: {'ok' if this else 'WRONG'}")
        good &= this
    return good


if __name__ == "__main__":
    sys.exit(0 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 8) else 1)
