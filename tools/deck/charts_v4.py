"""Charts for the 2026-11-24 evening deck update: RL from the pointing prompt, the in-distribution count probe, and the
inference-time interventions (LEACE erasure, late-MLP scaling). RL values are the paired comparisons in PROGRESS.md
§3.2m; probe and intervention values are read from reports/interventions/Qwen3.5-4B/.

    uv run --with matplotlib python tools/deck/charts_v4.py [reports/interventions/Qwen3.5-4B]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from style import AQUA, BLUE, GRAY, GRID, GREEN, INK, INK2, NAVY, ORANGE, OUT, VIOLET, YELLOW, bars  # noqa: E402

IV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.path.expanduser("~/Downloads/Prior_Counting/reports/interventions/Qwen3.5-4B"))

# ---- RL vs untrained, pointing prompt (paired items) -------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [5, 4]})
bars(axs[0], ["VLMBias\nanimals", "VLMBias,\nother topics", "Unedited\noriginals", "Held-out photos:\nleg removed", "Held-out photos:\nleg added"],
     [[78.7, 24.0, 79.1, 26.2, 26.0], [82.4, 23.9, 83.4, 15.1, 30.2]], [ORANGE, VIOLET],
     ["No training, pointing prompt", "RL from the pointing prompt (leg edits v2)"])
for x, lab in zip(range(5), ["p = 0.03", "n.s.", "p ≈ 0.05", "p = 0.009", "n.s."]):
    axs[0].text(x, 107, lab, ha="center", fontsize=9.5, color=INK2)
axs[0].set_title("The bias: no override beyond the trained category", loc="left", fontsize=13, color=INK)
bars(axs[1], ["Synthetic\ncanonical", "Synthetic\nedited", "Real-photo\nobjects", "Held-out photos:\nnull edit"],
     [[71.5, 58.7, 46.2, 88.7], [83.1, 69.8, 48.5, 94.6]], [ORANGE, VIOLET], ["", ""])
for x, lab in zip(range(4), ["p < 1e-4", "p < 1e-4", "p = 0.001", "p = 0.007"]):
    axs[1].text(x, 107, lab, ha="center", fontsize=9.5, color=INK2)
axs[1].set_title("Ordinary counting: better", loc="left", fontsize=13, color=INK)
axs[0].set_ylabel("Accuracy (%)")
for ax in axs:
    ax.set_ylim(0, 113)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "s_rl.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- in-distribution probe by layer ------------------------------------------------------------------------------
r = json.load(open(IV / "interventions_readout_iid.json"))["readout_iid"]
ls = sorted(int(k) for k in r["by_layer"])
g = lambda l: r["by_layer"][str(l)]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, key, title in ((axs[0], "edited animals 3-vs-5 balanced", "Edited animals: 3 vs 5 legs (balanced)"),
                       (axs[1], "unedited animals", "Unedited animals: reads 4"),
                       (axs[2], "edited other topics", "Edited images, other topics")):
    ax.plot(ls, [100 * g(l)["probe"][key] for l in ls], "-o", color=NAVY, ms=4, lw=2, label="probe (trained on other VLMBias subjects)")
    ax.plot(ls, [100 * g(l)["shuffled_within_topic"][key] for l in ls], ":", color=GRAY, lw=1.8, label="probe, labels shuffled within topic")
    ax.axhline(100 * r["majority_baseline"][key], color=ORANGE, ls="--", lw=1.4, label="majority label per topic")
    ax.axhline(100 * r["model_answer"][key], color=GREEN, ls="--", lw=1.4, label="the model's own answer")
    ax.set_title(title, loc="left", fontsize=12, color=INK); ax.set_xlabel("layer (answer position)")
    ax.set_ylim(-3, 105); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.tick_params(length=0)
axs[0].set_ylabel("Accuracy on held-out subjects (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=10.5)
fig.tight_layout(); fig.savefig(OUT / "d_iid_probe.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- interventions ----------------------------------------------------------------------------------------------
d = json.load(open(IV / "interventions.json"))
conds = [("No intervention", d["baseline"]), ("Erase familiar\ncount, layer 12", d["erase"]["L12"]),
         ("Erase, layer 20", d["erase"]["L20"]), ("Erase, layers\n12+16+20+24", d["erase"]["L12+L16+L20+L24"]),
         ("Late MLPs\n(27–30) × 0.5", d["mlp"]["0.5"]), ("Late MLPs\n(27–30) × 0", d["mlp"]["0.0"])]
sets = [("vlmbias_animals", "VLMBias animals", BLUE), ("vlmbias_other", "VLMBias, other topics", VIOLET),
        ("originals", "Unedited originals", GREEN), ("ctrl_real_photo_count", "Control: real-photo counting", AQUA),
        ("ctrl_color", "Control: color questions", YELLOW)]
fig, ax = plt.subplots(figsize=(14, 4.4))
bars(ax, [c for c, _ in conds], [[res[k]["acc"] for _, res in conds] for k, _, _ in sets], [c for _, _, c in sets],
     [lab for _, lab, _ in sets])
ax.set_ylabel("Accuracy (%), direct answer"); ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "d_interv.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("wrote", OUT)
