# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "safetensors", "numpy", "matplotlib"]
# ///
"""What did each trained LoRA change in the weights? CPU only, no base model needed.

Each adapter's update to one linear layer is dW = (alpha / r) * B @ A (B: out x r, A: r x in, r = 16). Everything below
is computed from the small factors (QR + an r x r SVD), never the full matrices:
  - size: ||dW||_F per layer and module (where does training put its change?);
  - effective rank: singular directions holding 90% of the update's energy (is the fix a few directions?);
  - alignment between adapters: cosine of the full updates <dW1, dW2>_F / (||dW1|| ||dW2||) per module and over the
    whole adapter (task-vector similarity; ~0 for unrelated updates in these dimensions), and the overlap of their
    top-4 output directions ||U1^T U2||_F^2 / 4 (chance ~ 4 / d_out).
Confound: every run used seed 0, so every adapter started from the same random A matrices (B starts at zero), which
can inflate similarity between all of them. Read similarities relative to each other; the gray-image control adapter
(conflict-blind: same task format, no visual signal) gives an empirical floor for "same setup, unrelated fix".
Question it serves: is there a component that every category's fix shares (a candidate "override the prior"
direction to write in directly), or is each fix its own?

    uv run tools/weights/analyze_adapters.py <dir with runs/<run>/v*/checkpoint-N/adapter_model.safetensors> [out_dir]
"""
import json
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize_results import display  # noqa: E402

KEY = re.compile(r"layers\.(\d+)\.(self_attn|linear_attn|mlp)\.(\w+)\.lora_([AB])(?:\.default)?\.weight$")
TOPK = 4


def load_adapter(path):
    """{(layer, 'block.module'): (B, A, scale)} for the language model; vision-tower keys are counted, not used."""
    cfg = json.loads((path.parent / "adapter_config.json").read_text())
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / (r ** 0.5 if cfg.get("use_rslora") else r)
    sd = load_file(str(path))
    parts, other = defaultdict(dict), 0
    for k, v in sd.items():
        m = KEY.search(k)
        if not m or "visual" in k:
            other += 1
            continue
        parts[(int(m.group(1)), f"{m.group(2)}.{m.group(3)}")][m.group(4)] = v.float()
    mods = {k: (d["B"], d["A"], scale) for k, d in parts.items() if "A" in d and "B" in d}
    return mods, other


def factor(B, A, s):
    """dW = s B A as U diag(S) V^T with U: out x r, V: in x r (orthonormal), from QR of the factors."""
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    Uc, S, Vch = torch.linalg.svd(s * Rb @ Ra.T)
    return Qb @ Uc, S, Qa @ Vch.T


def inner(m1, m2):
    """<dW1, dW2>_F = s1 s2 tr((B1^T B2)(A2 A1^T))."""
    (B1, A1, s1), (B2, A2, s2) = m1, m2
    return float(s1 * s2 * torch.trace((B1.T @ B2) @ (A2 @ A1.T)))


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    found = sorted(Path(root).glob("runs/*/v*/checkpoint-*/adapter_model.safetensors"))
    if not found:
        sys.exit(f"no adapters under {root}/runs/*/v*/checkpoint-*/")
    adapters = {}
    for p in found:
        run, ck = p.parts[-4], p.parent.name.split("-")[-1]
        name = f"{run}-ckpt{ck}"
        if name in adapters:
            continue
        mods, other = load_adapter(p)
        adapters[name] = mods
        print(f"{name}: {len(mods)} LM modules ({other} other tensors)")
    names = list(adapters)

    # ---- per adapter: size and effective rank per module -----------------------------------------------------------
    stats = {}
    for n in names:
        rows = {}
        for (l, mod), m in sorted(adapters[n].items()):
            U, S, V = factor(*m)
            e = (S ** 2).cumsum(0) / (S ** 2).sum()
            rows[f"{l}:{mod}"] = {"layer": l, "module": mod, "norm": float(S.norm()), "top_sv": float(S[0]),
                                  "eff_rank90": int((e < 0.9).sum()) + 1, "top1_share": float(e[0])}
        tot = sum(r["norm"] ** 2 for r in rows.values()) ** 0.5
        by_layer = defaultdict(float)
        for r in rows.values():
            by_layer[r["layer"]] += r["norm"] ** 2
        stats[n] = {"display": display(n), "total_norm": tot, "modules": rows,
                    "layer_share": {l: v / tot ** 2 for l, v in sorted(by_layer.items())},
                    "median_eff_rank90": float(np.median([r["eff_rank90"] for r in rows.values()])),
                    "median_top1_share": float(np.median([r["top1_share"] for r in rows.values()]))}

    # ---- between adapters: cosine of the updates, overall and per layer; top-direction overlap ---------------------
    pairs = {}
    for a, b in combinations(names, 2):
        common = sorted(set(adapters[a]) & set(adapters[b]))
        if not common:
            continue
        ip, na, nb = 0.0, 0.0, 0.0
        per_layer, overlap = defaultdict(lambda: [0.0, 0.0, 0.0]), []
        for k in common:
            x, ya, yb = inner(adapters[a][k], adapters[b][k]), inner(adapters[a][k], adapters[a][k]), inner(adapters[b][k], adapters[b][k])
            ip, na, nb = ip + x, na + ya, nb + yb
            pl = per_layer[k[0]]; pl[0] += x; pl[1] += ya; pl[2] += yb
            Ua = factor(*adapters[a][k])[0][:, :TOPK]; Ub = factor(*adapters[b][k])[0][:, :TOPK]
            overlap.append((float((Ua.T @ Ub).pow(2).sum()) / TOPK, TOPK / Ua.shape[0]))
        pairs[f"{a} | {b}"] = {"cosine": ip / (na * nb) ** 0.5,
                               "cosine_by_layer": {l: v[0] / (v[1] * v[2]) ** 0.5 for l, v in sorted(per_layer.items())},
                               "top4_output_overlap": float(np.mean([o for o, _ in overlap])),
                               "top4_overlap_chance": float(np.mean([c for _, c in overlap])), "modules": len(common)}
    (out / "adapters.json").write_text(json.dumps({"stats": stats, "pairs": pairs}, indent=1))
    figures(names, stats, pairs, out)
    for n in names:
        s = stats[n]
        top = sorted(s["layer_share"].items(), key=lambda kv: -kv[1])[:4]
        print(f"{n}: norm {s['total_norm']:.2f}; median eff. rank (90%) {s['median_eff_rank90']:.0f}/16, "
              f"top direction {100 * s['median_top1_share']:.0f}%; biggest layers {[(l, round(100 * v)) for l, v in top]}")
    for k, v in sorted(pairs.items(), key=lambda kv: -kv[1]["cosine"]):
        print(f"cos {v['cosine']:+.3f}  top-4 overlap {v['top4_output_overlap']:.3f} (chance {v['top4_overlap_chance']:.4f})  {k}")
    print("note: all runs share seed 0 (same initial A matrices); compare pairs with each other and with the gray-image control")
    print("wrote", out)


def short(n):
    return display(n).rsplit(" (", 1)[0].replace("Trained on ", "").replace("RL (GRPO) from the pointing prompt, on ", "RL: ")


def figures(names, stats, pairs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = 1 + max(r["layer"] for s in stats.values() for r in s["modules"].values())
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(names) + 1.5))
    M = np.array([[stats[n]["layer_share"].get(l, 0) for l in range(L)] for n in names])
    im = ax.imshow(100 * M, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(names)), [short(n) for n in names], fontsize=8); ax.set_xlabel("layer")
    ax.set_title("Share of each adapter's update by layer (%)", loc="left"); fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout(); fig.savefig(out / "layer_share.png", dpi=150); plt.close(fig)

    C = np.eye(len(names))
    for k, v in pairs.items():
        a, b = k.split(" | "); i, j = names.index(a), names.index(b); C[i, j] = C[j, i] = v["cosine"]
    fig, ax = plt.subplots(figsize=(0.55 * len(names) + 4, 0.55 * len(names) + 3))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(names)), [short(n) for n in names], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), [short(n) for n in names], fontsize=8)
    ax.set_title("Cosine between adapters' weight updates", loc="left"); fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout(); fig.savefig(out / "adapter_cosine.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "adapters"
    main(root, Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "reports" / "weights")
