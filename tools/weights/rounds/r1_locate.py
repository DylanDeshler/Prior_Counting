"""Round 1: where does the leg-edit v2 (numbers) fix live in weight space? Scale, layer blocks, module types."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from local_lab import Lab
A = os.path.expanduser("~/Downloads/adapters_extract/runs")
V2N = glob.glob(f"{A}/part2-conflict-count-number-qwen3.5-s0/v*/checkpoint-222")[0]
lab = Lab(os.path.expanduser("~/Documents/research/smoke_data"))
lab.run("base")
for s in (1.0, 0.5, 1.5, 2.0):
    with lab.edit(lab.adapter_delta(V2N, scale=s)):
        lab.run(f"v2n x{s}")
for lo, hi in ((0, 7), (8, 15), (16, 23), (24, 31), (14, 19)):
    with lab.edit(lab.adapter_delta(V2N, layers=range(lo, hi + 1))):
        lab.run(f"v2n only L{lo}-{hi}")
    with lab.edit(lab.adapter_delta(V2N, layers=[l for l in range(32) if not lo <= l <= hi])):
        lab.run(f"v2n without L{lo}-{hi}")
for mods, lab_ in ((["self_attn."], "attention (8 layers)"), (["linear_attn."], "linear attention"), (["mlp."], "MLP")):
    with lab.edit(lab.adapter_delta(V2N, modules=mods)):
        lab.run(f"v2n only {lab_}")
