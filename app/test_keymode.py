"""Headless key-mode run: python test_keymode.py [seconds]"""
import sys, time
import search
store = search.Store(search.FOUND_PATH.replace("found.jsonl", "test_found.jsonl"))
s = search.Searcher(store)
s.init_engine()
print("engine:", s.state, s.error or "")
secs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
for net, rules in (("eth", [{"type": "pattern", "value": "dead00", "position": "start"},
                            {"type": "run", "position": "any", "min": 7}]),
                   ("tron", [{"type": "pattern", "value": "TRXXX", "position": "start"},
                             {"type": "run", "position": "start", "min": 4}])):
    s.start({"mode": "key", "network": net, "rules": rules, "intensity": "normal"})
    time.sleep(secs)
    s.stop()
    time.sleep(2)
    st = s.status()["session"]
    print(f"[{net}] rate {st['rate']/1e6:.0f} M/s checked {st['checked']/1e9:.1f} G found {st['found']} "
          f"mismatch {st['mismatch']} dropped {st['dropped']} related_skipped {st['related_skipped']}")
    for r in st["rules"]:
        print("    best", r["best"], "hits", r["hits"])
recs = [r for r in store.load() if r.get("kind") == "key"]
for r in recs[-4:]:
    print(r["address"], r["score"], r["private_key"][:10] + "...")
