"""Round 7: the held-back TEST half (VLMBias subjects never used in the search) for the untrained model and the best
edits, so the dev gains can be checked for selection noise. Logged with a 'TEST:' prefix (not part of the dev search)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from local_lab import Lab, LOG
from pathlib import Path
A = os.path.expanduser("~/Downloads/adapters_extract/runs")
ck = lambda run: glob.glob(f"{A}/{run}/v*/checkpoint-*")[0]
V2N, SYN = ck("part2-conflict-count-number-qwen3.5-s0"), ck("conflict-count-number-qwen3.5-s0")
lab = Lab(Path(os.path.expanduser("~/Documents/research/smoke_data")))
d = lab.adapter_delta
T = ["test_animals", "test_other", "test_originals"]
# the best valid dev runs so far (re-read the log so round 6 winners are included)
runs = [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()]
base_o = next(r for r in runs if r["label"] == "base")["results"]["dev_originals"]["acc"]
valid = [r for r in runs if not r["label"].startswith("TEST") and r["results"].get("dev_originals", {}).get("acc", 0) >= base_o - 5]
top = sorted(valid, key=lambda r: -r["results"]["dev_other"]["acc"])[:3]
print("top dev runs:", [(r["label"], r["results"]["dev_other"]["acc"]) for r in top], flush=True)
SPECS = {  # label -> edits (only labels this script knows how to rebuild)
    "legs v2 + synthetic (x1.0)": lambda: [d(V2N), d(SYN)],
    "synthetic count": lambda: [d(SYN)],
    "v2n x1.0": lambda: [d(V2N)],
}
for ws in (1.0, 1.25, 1.5, 1.75):
    SPECS[f"legs L0-23 + synthetic x{ws}"] = (lambda ws=ws: [d(V2N, layers=range(24)), d(SYN, scale=ws)])
for ws in (1.25, 1.5):
    SPECS[f"legs L0-23 + synthetic L0-23 x{ws}"] = (lambda ws=ws: [d(V2N, layers=range(24)), d(SYN, scale=ws, layers=range(24))])
SPECS["legs + synthetic x1.5"] = lambda: [d(V2N), d(SYN, scale=1.5)]
lab.run("TEST: base", names=T, note="R7: untrained model on the held-back test half")
for label in dict.fromkeys(["v2n x1.0", "synthetic count", "legs v2 + synthetic (x1.0)"] + [r["label"] for r in top]):
    if label in SPECS:
        with lab.edit(*SPECS[label]()):
            lab.run(f"TEST: {label}", names=T, note=f"R7: test half for dev run '{label}'")
