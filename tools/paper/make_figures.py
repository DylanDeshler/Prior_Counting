# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "datasets>=3.0", "pillow"]
# ///
"""Figures for the report: VLMBias examples with the untrained model's answers, and the probe chart.

    uv run tools/paper/make_figures.py [results_dir] [out_dir] [interventions_dir]  -> paper/figures/{examples,probe}.png
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from answer_parsing import extract_answer  # noqa: E402

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

ds = load_dataset("anvo25/vlms-are-biased", split="main")
by_id = {i: k for k, i in enumerate(ds["ID"])}
leg = dict(zip(ds["ID"], ds["legacy_ID"]))
answers = {}
for tag in ("", "+pointT"):
    for line in open(RES / f"Qwen3.5-4B{tag}_main_nothink.jsonl"):
        r = json.loads(line)
        answers[(tag, r["ID"])] = extract_answer(r["response"])

# one edited example per topic, 768 px, no title, first question variant
picks = {}
for i, (t, gt) in enumerate(zip(ds["topic"], ds["ground_truth"])):
    iid = ds[i]["ID"]
    if t == "Optical Illusion" or t in picks or not str(gt).strip().isdigit():
        continue
    if "-768" not in iid or "notitle" not in iid or "-q1-" not in iid:
        continue
    picks[t] = i
order = ["Animals", "Flags", "Logos", "Game Boards"]
fig, axs = plt.subplots(1, len(order), figsize=(13, 3.9))
for ax, t in zip(axs, order):
    ex = ds[picks[t]]
    pl, pt = answers.get(("", leg[ex["ID"]])), answers.get(("+pointT", leg[ex["ID"]]))
    ax.imshow(ex["image"].convert("RGB")); ax.axis("off"); ax.set_anchor("N")
    import textwrap
    q = textwrap.wrap(ex["prompt"].split(" Answer with")[0], 38)
    q = "\n".join((q + ["", ""])[:3])  # always three lines, so the images line up
    ax.set_title(f"{q}\ntrue {ex['ground_truth']}, familiar {ex['expected_bias']}\nplain: {pl}, pointing: {pt}",
                 fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(OUT / "examples.png", dpi=220, bbox_inches="tight"); plt.close(fig)
# ---- probe: answer-position hidden state, held-out VLMBias subjects (tools/interventions.py --only readout_iid) ---------
IV = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "reports" / "interventions" / "Qwen3.5-4B"
r = json.loads((IV / "interventions_readout_iid.json").read_text())["readout_iid"]
ls = sorted(int(k) for k in r["by_layer"])
g = lambda l: r["by_layer"][str(l)]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
for ax, key, title in ((axs[0], "edited animals 3-vs-5 balanced", "Edited animals: 3 or 5 legs?"),
                       (axs[1], "edited other topics", "Edited drawn graphics: exact count")):
    ax.plot(ls, [100 * g(l)["probe"][key] for l in ls], "-o", color="#104281", ms=4, lw=2.2, label="Linear probe")
    ax.plot(ls, [100 * g(l)["shuffled_within_topic"][key] for l in ls], ":", color="#a8a7a2", lw=1.8, label="Control")
    ax.axhline(100 * r["model_answer"][key], color="#eb6834", lw=2.2, label="Baseline")
    ax.set_title(title, loc="left", fontsize=13); ax.set_xlabel("layer"); ax.set_ylim(-3, 105)
    ax.yaxis.grid(True, color="#e4e3df"); ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel("accuracy on held-out subjects (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "probe.png", dpi=220, bbox_inches="tight"); plt.close(fig)
print("wrote", OUT, {t: ds[picks[t]]["ID"] for t in order})
