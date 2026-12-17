"""Charts for the 15-minute talk (2026-12-07).
  talk_probe.png     the true count is decodable from the answer-position state while the model answers wrong
  talk_tricks.png    prompt variants on the untrained model (main slide subset; the full list is in the appendix)
  talk_training.png  every fine-tuning family
Values: reports/interventions/Qwen3.5-4B/interventions_readout_iid.json, reports/tricks/tricks.json, PROGRESS.md §3.0.

    uv run --with matplotlib python tools/deck/charts_talk.py [interventions dir]
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from style import BLUE, GRAY, INK, INK2, NAVY, ORANGE, OUT, plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.path.expanduser("~/Downloads/Prior_Counting/reports/interventions/Qwen3.5-4B"))
T = json.loads((ROOT / "reports" / "tricks" / "tricks.json").read_text())["tricks"]


def style_ax(ax):
    ax.xaxis.grid(True, color="#e4e3df", zorder=0); ax.tick_params(length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


# ---- probe ------------------------------------------------------------------------------------------------------------
r = json.loads((IV / "interventions_readout_iid.json").read_text())["readout_iid"]
ls = sorted(int(k) for k in r["by_layer"])
g = lambda l: r["by_layer"][str(l)]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
for ax, key, title in ((axs[0], "edited animals 3-vs-5 balanced", "Edited animals: 3 or 5 legs?"),
                       (axs[1], "edited other topics", "Edited drawn graphics: exact count")):
    ax.plot(ls, [100 * g(l)["probe"][key] for l in ls], "-o", color=NAVY, ms=4, lw=2.2, label="Linear probe")
    ax.plot(ls, [100 * g(l)["shuffled_within_topic"][key] for l in ls], ":", color=GRAY, lw=1.8, label="Control")
    ax.axhline(100 * r["model_answer"][key], color=ORANGE, lw=2.2, label="Baseline")
    ax.set_title(title, loc="left", fontsize=13, color=INK); ax.set_xlabel("layer")
    ax.set_ylim(-3, 105); ax.yaxis.grid(True, color="#e4e3df"); ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel("accuracy on held-out subjects (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "talk_probe.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def panel_chart(rows, refs, fname, note, height):
    """rows: [(label, animals, graphics, originals, color)]; refs: {name: (animals, graphics, originals, color)}."""
    fig, axs = plt.subplots(1, 3, figsize=(15, height), sharey=True)
    y = list(range(len(rows)))[::-1]
    for k, (ax, title) in enumerate(zip(axs, ("Edited animals", "Edited drawn graphics", "Unedited originals"))):
        vals = [row[k + 1] for row in rows]
        ax.barh(y, vals, color=[row[4] for row in rows], height=0.68, zorder=3)
        for yi, v in zip(y, vals):
            ax.text(v + 1.2, yi, f"{v:.0f}", va="center", fontsize=10, color=INK)
        for name, ref in refs.items():
            ax.axvline(ref[k], color=ref[3], ls="--", lw=1.4, zorder=4, label=name)
        ax.set_xlim(0, 108); ax.set_title(title, loc="left", fontsize=13, color=INK); style_ax(ax)
    axs[0].set_yticks(y, [row[0] for row in rows], fontsize=11)
    h, l = axs[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, frameon=False, fontsize=11, ncol=len(l), loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.03, note, fontsize=10, color=INK2)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=200, bbox_inches="tight"); plt.close(fig)


# ---- prompting --------------------------------------------------------------------------------------------------------
order = [("", "Plain question"), ("+cot", "Think step by step"), ("+think", "Thinking mode"), ("+debias", "Ignore what you expect"),
         ("+describe", "Describe the image, then count"), ("+recount", "Ask it to look again"),
         ("+defam", "Flip the image, rename the object"),
         ("+pointT", "Point at each item, then count"), ("+pointDebias", "Point + ignore what you expect"),
         ("+pointTrecount", "Point, then ask it to look again")]
rows = [(lab, T[t]["acc_animals"], T[t]["acc_other"], T[t]["acc_orig"], ORANGE if t.startswith("+point") else (GRAY if t == "" else BLUE))
        for t, lab in order if t in T]
panel_chart(rows, {}, "talk_tricks.png", "Accuracy (%). Untrained Qwen3.5-4B, greedy decoding; 546 edited animals, 1,446 edited drawn graphics, "
            "163 unedited originals.", 5.6)

# ---- fine-tuning: data and method on separate charts -------------------------------------------------------------------
REFS = {"untrained, point at each item": (78.8, 23.0, 77.9, ORANGE), "untrained, plain question": (0.0, 17.4, 96.9, GRAY)}


def grouped_chart(groups, fname, note, height):
    """groups: [(header or None, [(label, animals, graphics, originals)])]; headers are drawn as bold rows without bars."""
    rows, heads = [], []
    for head, items in groups:
        if head:
            heads.append(len(rows)); rows.append((head, None, None, None))
        rows += items
    fig, axs = plt.subplots(1, 3, figsize=(15, height), sharey=True)
    y = list(range(len(rows)))[::-1]
    for k, (ax, title) in enumerate(zip(axs, ("Edited animals", "Edited drawn graphics", "Unedited originals"))):
        for yi, row in zip(y, rows):
            if row[1] is None:
                continue
            ax.barh(yi, row[k + 1], color=NAVY, height=0.68, zorder=3)
            ax.text(row[k + 1] + 1.2, yi, f"{row[k + 1]:.0f}", va="center", fontsize=10, color=INK)
        for name, ref in REFS.items():
            ax.axvline(ref[k], color=ref[3], ls="--", lw=1.4, zorder=4, label=name)
        ax.set_xlim(0, 108); ax.set_title(title, loc="left", fontsize=13, color=INK); style_ax(ax)
    axs[0].set_yticks(y, [row[0] for row in rows], fontsize=11)
    for idx, lab in zip(y, axs[0].get_yticklabels()):
        if rows[len(rows) - 1 - idx][1] is None:
            lab.set_fontweight("bold"); lab.set_color(INK2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=11, ncol=len(l), loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.03, note, fontsize=10, color=INK2)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=200, bbox_inches="tight"); plt.close(fig)


grouped_chart([(None, [("Synthetic edited objects", 40.5, 23.9, 72.4), ("Synthetic objects without a familiar count", 49.5, 25.6, 65.0),
                       ("Real-photo object counts", 51.1, 22.5, 71.8), ("Animal-leg photo edits", 90.5, 26.3, 78.5),
                       ("Other body parts, legs held out", 69.4, 25.4, 65.0), ("All body parts, legs included", 92.3, 26.0, 68.7)])],
              "talk_train_data.png", "Accuracy (%). Same method for every row: LoRA supervised fine-tuning with point-list answers. No VLMBias data.", 4.4)
grouped_chart([("Data: animal-leg photo edits", [("Supervised, point-list answers", 90.5, 26.3, 78.5), ("Supervised, number answers", 96.5, 16.4, 86.5),
                                                 ("Reinforcement learning (GRPO)", 82.2, 23.9, 83.4)]),
               ("Data: other body parts, animals held out", [("Supervised, point-list answers ", 71.8, 22.8, 63.2),
                                                             ("Reinforcement learning (GRPO) ", 78.0, 20.5, 76.7)]),
               ("Data: animal-leg edits and synthetic objects", [("Two supervised adapters merged", 96.0, 24.8, 83.4)]),
               ("Data: leg, synthetic and body-part edit pairs", [("Preference training (A-DPO)", 58.4, 21.4, 92.0)])],
              "talk_train_method.png", "Accuracy (%). Rows within a group share their training data. RL starts from the pointing prompt. No VLMBias data.", 5.8)
print("wrote", OUT)
