"""Round 2: adapter arithmetic. Each category's fix alone, then sums (task arithmetic): leg fix (animals) +
synthetic-count fix (best other-topics adapter in the full eval) + real-photo count fix, at full and reduced weights."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from local_lab import Lab
A = os.path.expanduser("~/Downloads/adapters_extract/runs")
ck = lambda run: glob.glob(f"{A}/{run}/v*/checkpoint-*")[0]
V2N, SYN, REAL, V1N, BLIND = (ck("part2-conflict-count-number-qwen3.5-s0"), ck("conflict-count-number-qwen3.5-s0"),
                              ck("real-count-number-qwen3.5-s0"), ck("part-conflict-count-number-qwen3.5-s0"), ck("conflict-blind-number-qwen3.5-s0"))
lab = Lab(os.path.expanduser("~/Documents/research/smoke_data"))
d = lab.adapter_delta
for name, path, note in (("synthetic count", SYN, "R2: synthetic conflict pairs, numbers (other topics 23.6 in the full eval)"),
                         ("real count", REAL, "R2: real-photo objects, numbers"), ("legs v1 count", V1N, "R2: leg edits v1, numbers"),
                         ("gray-image control", BLIND, "R2: synthetic pairs with images grayed (no visual signal)")):
    with lab.edit(d(path)):
        lab.run(name, note=note)
for w in (1.0, 0.7):
    with lab.edit(d(V2N, scale=w), d(SYN, scale=w)):
        lab.run(f"legs v2 + synthetic (x{w})", note=f"R2: task arithmetic, both fixes at weight {w}")
    with lab.edit(d(V2N, scale=w), d(REAL, scale=w)):
        lab.run(f"legs v2 + real (x{w})", note=f"R2: task arithmetic, legs + real-photo counting at weight {w}")
    with lab.edit(d(V2N, scale=w), d(SYN, scale=w), d(REAL, scale=w)):
        lab.run(f"legs v2 + synthetic + real (x{w})", note=f"R2: three fixes summed at weight {w}")
with lab.edit(d(SYN, scale=1.5)):
    lab.run("synthetic count x1.5", note="R2: amplify the synthetic fix")
