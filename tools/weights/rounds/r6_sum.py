"""Round 6 (from rounds 1-2): legs v2 + synthetic was superadditive (other topics 33 vs 11 and 24 alone; originals at
the guardrail), and the leg fix's late layers only cost originals. Sweep the sum: leg fix without late layers,
synthetic weight 1.0-1.75, synthetic late layers on/off."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from local_lab import Lab
from pathlib import Path
A = os.path.expanduser("~/Downloads/adapters_extract/runs")
ck = lambda run: glob.glob(f"{A}/{run}/v*/checkpoint-*")[0]
V2N, SYN = ck("part2-conflict-count-number-qwen3.5-s0"), ck("conflict-count-number-qwen3.5-s0")
lab = Lab(Path(os.path.expanduser("~/Documents/research/smoke_data")), synth=Path(os.path.expanduser("~/Documents/research/local_data")))
d = lab.adapter_delta
early = range(0, 24)
for ws in (1.0, 1.25, 1.5, 1.75):
    with lab.edit(d(V2N, layers=early), d(SYN, scale=ws)):
        lab.run(f"legs L0-23 + synthetic x{ws}", note=f"R6: leg fix without late layers + synthetic fix x{ws}")
for ws in (1.25, 1.5):
    with lab.edit(d(V2N, layers=early), d(SYN, scale=ws, layers=early)):
        lab.run(f"legs L0-23 + synthetic L0-23 x{ws}", note=f"R6: both fixes without late layers, synthetic x{ws}")
with lab.edit(d(V2N), d(SYN, scale=1.5)):
    lab.run("legs + synthetic x1.5", note="R6: full leg fix + synthetic x1.5")
