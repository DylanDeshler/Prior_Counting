"""Round 5 (from round 1: the leg fix's late layers are dead weight and amplifying the whole adapter broke the
originals): keep only the early/mid layers of the leg fix and amplify them; and the same for the synthetic fix."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from local_lab import Lab
from pathlib import Path
A = os.path.expanduser("~/Downloads/adapters_extract/runs")
ck = lambda run: glob.glob(f"{A}/{run}/v*/checkpoint-*")[0]
V2N, SYN = ck("part2-conflict-count-number-qwen3.5-s0"), ck("conflict-count-number-qwen3.5-s0")
lab = Lab(Path(os.path.expanduser("~/Documents/research/smoke_data")), synth=Path(os.path.expanduser("~/Documents/research/local_data")))
d = lab.adapter_delta
lab.run("base (with synthetic control)", note="R5: untrained, now also scored on held-out synthetic families")
for hi in (23, 15):
    for s in (1.0, 1.5, 2.0):
        with lab.edit(d(V2N, scale=s, layers=range(0, hi + 1))):
            lab.run(f"v2n L0-{hi} x{s}", note=f"R5: leg fix without its late layers (>{hi}), scaled x{s}")
with lab.edit(d(V2N, scale=1.5, layers=range(0, 24)), d(SYN, scale=1.0, layers=range(0, 24))):
    lab.run("v2n L0-23 x1.5 + synthetic L0-23", note="R5: early/mid leg fix amplified + early/mid synthetic fix")
