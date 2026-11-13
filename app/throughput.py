"""Sustained end-to-end search speed (both kernels, two streams, host loop), nothing is saved:

    python throughput.py                     seed mode, 1 / 5 / 10 / 20 / 50 / 100 addresses per phrase
    python throughput.py seed 1 20           seed mode, the given numbers of addresses per phrase
    python throughput.py key [eth|tron]      private-key mode
ENGINE_OPTS='{"KEY": value}' overrides build options."""
import json
import os
import sys
import time

import search

opts = json.loads(os.environ.get("ENGINE_OPTS", "{}"))
args = sys.argv[1:] or ["seed"]
mode = args[0]
s = search.Searcher(search.Store(search.FOUND_PATH.replace("found.jsonl", "test_found.jsonl")), engine_options=opts)
s.init_engine()
print("options", opts, "| state", s.state, s.error or "")
# rules nobody will ever hit, so only the search itself is measured
RULE = {"eth": {"type": "pattern", "value": "0123456789abcdef", "position": "start"},
        "tron": {"type": "pattern", "value": "TXXXXXXXXXXXXX", "position": "start"}}


def run(cfg, label, warm=4, secs=12):
    s.start(cfg)
    time.sleep(warm)
    c0, t0 = s.session["checked"], time.time()
    time.sleep(secs)
    rate = (s.session["checked"] - c0) / (time.time() - t0)
    n = s.session["naddr"]
    s.stop()
    extra = f"  = {rate / n:,.0f} phrases/s" if cfg["mode"] == "seed" else ""
    print(f"{label:28s} {rate:15,.0f} /s{extra}", flush=True)


if mode == "key":
    for net in args[1:] or ["eth", "tron"]:
        run({"mode": "key", "network": net, "intensity": "normal", "rules": [RULE[net]]}, f"key {net}")
else:
    for n in [int(a) for a in args[1:]] or [1, 5, 10, 20, 50, 100]:
        run({"mode": "seed", "network": "eth", "intensity": "normal", "addresses": n, "rules": [RULE["eth"]]},
            f"seed eth, {n} addr/phrase")
