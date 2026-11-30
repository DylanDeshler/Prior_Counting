"""Round 4: a direct low-rank write. The gradient of 'answer the true count' (cross-entropy over digits) w.r.t. the MLP
output projections of chosen layers, summed over non-VLMBias items from three categories (legs, non-leg parts,
rendered synthetic families), truncated to its top-k singular directions and written as ONE step whose size is
chosen on held-out non-VLMBias items. Targets: layers 14-19 (patching located the trained fix there) and 24-30
(attribution: where the familiar count is pushed)."""
import os, sys, time
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from local_lab import Lab, local_items
SMOKE, SYN = Path(os.path.expanduser("~/Documents/research/smoke_data")), Path(os.path.expanduser("~/Documents/research/local_data"))
lab = Lab(SMOKE, synth=SYN)
rng = np.random.default_rng(2)
items = lambda root, pool, n=None: [it for it in local_items(root, pool, rng, n) if it.kind == "count"]
train = items(SMOKE, "parts/conflict_v2") + items(SMOKE, "parts3/conflict") + items(SYN, "e1/conflict", 120)
held = items(SMOKE, "tests/P/conflict") + items(SYN, "e1/val_conflict")
lab.sets["heldout_nonvlmbias"] = held
print("train", len(train), "held", len(held), flush=True)
key = lambda l: f"base_model.model.model.language_model.layers.{l}.mlp.down_proj"
for lo, hi in ((24, 30),):  # 14-19 done (2026-11-24); harmful at every size
    t = time.time()
    G = lab.grad(train, [key(l) for l in range(lo, hi + 1)])
    print(f"gradient L{lo}-{hi}: {time.time() - t:.0f}s", flush=True)
    for k in (1, 4):
        best = None
        for rho in (0.002, 0.005, 0.01, 0.02, 0.04):
            with lab.edit(lab.lowrank_step(G, k, rho)):
                h = lab.score(["heldout_nonvlmbias"])["heldout_nonvlmbias"]["acc"]
            print(f"  L{lo}-{hi} k={k} rho={rho}: held-out {h:.1f}", flush=True)
            if best is None or h > best[1]:
                best = (rho, h)
        with lab.edit(lab.lowrank_step(G, k, best[0])):
            lab.run(f"grad write MLP L{lo}-{hi} rank {k}", names=[n for n in lab.sets if not n.startswith("test_") and n != "heldout_nonvlmbias"],
                    note=f"R4: one rank-{k} step on down_proj L{lo}-{hi}, gradient of true-count CE over {len(train)} legs/parts/synthetic "
                         f"items; size rho={best[0]} x |W| chosen on held-out non-VLMBias ({best[1]:.0f}%)")
