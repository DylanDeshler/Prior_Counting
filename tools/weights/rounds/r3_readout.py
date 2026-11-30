"""Round 3: rewrite only lm_head's 10 digit rows (W0 + D), model frozen, fit on non-VLMBias data from one or several
categories (legs, non-leg parts, rendered synthetic families). L2 strength chosen on held-out non-VLMBias items
(tests/P/conflict + e1/val_conflict). Scored like greedy decoding (a digit must beat the best non-digit token)."""
import os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from local_lab import Lab, local_items
from pathlib import Path
import numpy as np
SMOKE, SYN = Path(os.path.expanduser("~/Documents/research/smoke_data")), Path(os.path.expanduser("~/Documents/research/local_data"))
lab = Lab(SMOKE, synth=SYN)
rng = np.random.default_rng(1)
items = lambda root, pool: [it for it in local_items(root, pool, rng, None) if it.kind == "count"]
t = time.time()
cache = {k: (v, *lab.final_states(v)) for k, v in lab.sets.items() if not k.startswith("test_")}
train = {"legs": items(SMOKE, "parts/conflict_v2") + items(SMOKE, "parts/count"), "nonleg_parts": items(SMOKE, "parts3/conflict"),
         "synthetic": items(SYN, "e1/conflict")}
tc = {k: (v, *lab.final_states(v)) for k, v in train.items()}
held = items(SMOKE, "tests/P/conflict") + items(SYN, "e1/val_conflict")
Hh, NDh = lab.final_states(held); yh = torch.tensor([it.truth for it in held])
print(f"cached states in {time.time() - t:.0f}s", flush=True)
W0 = lab.digit_rows()
lab.log("readout: untrained (cached check)", lab.score_readout(cache, torch.zeros_like(W0)), note="R3: cached-state scoring reproduces the base run?")

def fit(H, ND, y, lam):
    D = torch.zeros_like(W0, requires_grad=True)
    opt = torch.optim.LBFGS([D], max_iter=300, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(torch.cat([H @ (W0 + D).T, ND[:, None]], 1), y) + lam * (D ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return D.detach()

def held_acc(D):
    L = Hh @ (W0 + D).T; md, am = L.max(1)
    return float(((md > NDh) & (am == yh)).float().mean())

for name, parts in (("legs", ["legs"]), ("non-leg parts", ["nonleg_parts"]), ("synthetic", ["synthetic"]),
                    ("legs + parts + synthetic", ["legs", "nonleg_parts", "synthetic"])):
    H = torch.cat([tc[p][1] for p in parts]); ND = torch.cat([tc[p][2] for p in parts])
    y = torch.tensor([it.truth for p in parts for it in tc[p][0]])
    grid = {lam: fit(H, ND, y, lam) for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)}
    accs = {lam: held_acc(D) for lam, D in grid.items()}
    best = max(accs, key=accs.get)
    lab.log(f"readout rewrite: {name}", lab.score_readout(cache, grid[best]),
            note=f"R3: digit rows fit on {name} (n={len(y)}), lambda {best} by held-out non-VLMBias acc {100 * accs[best]:.0f}%; "
                 f"|D|/|W0| = {float(grid[best].norm() / W0.norm()):.2f}")
