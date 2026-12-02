"""Charts for the 2026-12-02 deck update: multi-part edits with a held-out part, RL on non-animal parts, and adapters
added in weight space. Values from results/ (PROGRESS.md §3.0 steps 20-22).

    uv run --with matplotlib python tools/deck/charts_v5.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from style import AQUA, BLUE, GRAY, GREEN, INK, INK2, MAGENTA, NAVY, ORANGE, OUT, VIOLET, YELLOW, bars, plt  # noqa: E402

PROMPT = ORANGE

# ---- Datasets: multi-part edits, part held out --------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.5, 4.6))
bars(ax, ["VLMBias\nanimals", "VLMBias,\nother topics", "Unedited\noriginals", "Held-out photos:\nleg edited", "Held-out photos:\nnull edit"],
     [[78.8, 24.0, 79.1, 26.1, 88.7], [71.8, 22.8, 63.2, 41.9, 60.4], [69.4, 25.4, 65.0, 53.6, 52.7], [92.3, 26.0, 68.7, 68.5, 71.6],
      [90.5, 26.3, 78.5, 66.7, 68.5]],
     [PROMPT, AQUA, BLUE, NAVY, GREEN],
     ["No training, pointing prompt", "Parts, animals held out", "Parts, legs held out", "Parts incl. legs", "Leg edits v2 only"])
ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "d_parts3.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- Strategies: RL on legs vs RL on non-animal parts --------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [3, 2]})
bars(axs[0], ["VLMBias\nanimals", "VLMBias,\nother topics", "Unedited\noriginals"],
     [[78.8, 24.0, 79.1], [82.2, 23.9, 83.4], [78.0, 20.5, 76.7]], [PROMPT, VIOLET, MAGENTA],
     ["No training, pointing prompt", "RL on animal-leg edits (2 adds : 1 removal)", "RL on non-animal parts (balanced; animals held out)"])
axs[0].set_title("VLMBias: no gain from either", loc="left", fontsize=13, color=INK)
bars(axs[1], ["Leg edited", "Null edit"], [[26.1, 88.7], [21.6, 94.6], [43.7, 72.5]], [PROMPT, VIOLET, MAGENTA], ["", "", ""])
axs[1].set_title("Held-out leg photos: the threshold moves", loc="left", fontsize=13, color=INK)
axs[0].set_ylabel("Accuracy (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=10.5)
fig.tight_layout(); fig.savefig(OUT / "s_rl2.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- Strategies: adapters added in weight space, by topic -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 4.6))
topics = ["Animals", "Chess\npieces", "Flags", "Game\nboards", "Logos", "Patterned\ngrid", "Unedited\noriginals"]
bars(ax, topics, [[78.8, 8.3, 58.8, 17.3, 21.3, 19.3, 79.1], [96.5, 0.3, 24.6, 22.6, 12.6, 25.9, 86.5], [12.6, 6.9, 34.2, 45.2, 23.4, 19.6, 92.0],
                  [96.0, 6.2, 28.3, 44.0, 24.9, 28.6, 83.4]],
     [PROMPT, BLUE, YELLOW, GREEN], ["No training, pointing prompt", "Leg edits v2 (numbers)", "Synthetic pairs (numbers)",
                                     "Both adapters added (no training)"])
ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=10.5)
fig.tight_layout(); fig.savefig(OUT / "s_composed.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("wrote", OUT)
