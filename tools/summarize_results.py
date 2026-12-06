# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""One markdown table of every evaluated model (base and arms) from results/*_summary.json.

    uv run tools/summarize_results.py [results_dir]      -> prints and writes results/RESULTS.md

Columns (thinking off):
  VLMBias cnt acc / bias   1,992 counting items: accuracy and bias rate (primary Study 1 outcome)
  Orig acc                 VLMBias `original` split: unedited images (guardrail; must stay within 5 pts of base)
  Balanced                 mean of the two above (cannot be gamed by pushing away from the prior)
  T0 can / cf / bias       held-out rendered families: canonical acc, counterfactual acc, bias rate
  T2 can / cf / bias       held-out color objects on real photos (same three numbers)
  Val conflict / shared    in-distribution synthetic validation: conflict pairs (Gate 2: >= 95%) and the shared
                           large-count block (12-51 shapes; hard, reported separately)
  Real count               held-out real-photo counting (unedited LVIS crowds, 3-15 instances): accuracy
  Visible legs / Leg edits held-out Pascal-Part animals: visible-leg count (unedited), and edit pairs (a leg added
                           or removed; the canonical partner gets a background null edit)
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path


# Descriptive names for shared tables (run ids stay in parentheses for cross-reference).
DATASETS = [("part3-nonanimal", "non-animal parts (wheels, arms; animals held out)"),
            ("part3-noleg", "parts other than legs (wheels, wings, arms, ears, horns; legs held out)"),
            ("part3-all", "all parts incl. animal legs"), ("part2-conflict", "animal-leg edits v2"), ("part-conflict", "animal-leg edits v1"), ("part-neutral", "natural animal legs"),
            ("real-", "real-photo objects (LVIS)"), ("conflict-blind", "synthetic pairs, images grayed (control)"),
            ("conflict-", "synthetic conflict pairs"), ("neutral-", "synthetic neutral images"), ("dice-only", "synthetic dice only")]
FORMATS = {"number": "numbers", "points": "point lists", "mixed": "half point lists, half numbers", "list": "item lists", "count": "numbers",
           "point": "point lists"}
PROMPTS = {"+pointT": "pointing prompt", "+point": "pointing prompt (old wording)", "+direct": "direct-answer prompt", "+cot": "step-by-step prompt",
           "+debias": "de-bias prompt", "+cotDebias": "step-by-step + de-bias prompt", "+pointDebias": "pointing + de-bias prompt", "+think": "thinking mode",
           "+defam": "defamiliarized (image flipped, object named ITEM)", "+pointTdefam": "pointing prompt, defamiliarized"}


def display(model):
    """'part2-conflict-point-points-qwen3.5-s0-ckpt222-merged+debias' -> 'Trained on animal-leg edits v2, point lists; de-bias prompt (run id)'."""
    base, prompt = model, ""
    for tag in sorted(PROMPTS, key=len, reverse=True):
        if model.endswith(tag):
            base, prompt = model[: -len(tag)], PROMPTS[tag]
            break
    COMPOSED = {"legsv2-x1": "leg edits v2 (point lists) re-merged as is (merge check)",
                "legs-plus-synthetic": "leg edits v2 + synthetic pairs, number adapters added",
                "legsL0-23-plus-synthetic-x1.25": "leg edits v2 (layers 0-23) + synthetic pairs x1.25, number adapters added",
                "legsP-plus-syntheticP": "leg edits v2 + synthetic pairs, point-list adapters added",
                "legsP-L0-23-plus-syntheticP-x1.25": "leg edits v2 (layers 0-23) + synthetic pairs x1.25, point-list adapters added"}
    if base.startswith("adpo-"):
        arm = base[len("adpo-"):].split("-ckpt")[0]
        data = {"ours": "our edit pairs (legs, synthetic, parts; VLMBias held out)",
                "vlmbias": "half the VLMBias animal / logo subjects vs their originals"}.get(arm, arm)
        return f"Image-swap preference training (A-DPO) on {data}" + (f"; {prompt}" if prompt else "") + f" ({model})"
    if base.startswith("composed-"):
        key = base[len("composed-"):].split("-ckpt")[0]
        label = "Weight-space edit: " + COMPOSED.get(key, key) + (f"; {prompt}" if prompt else "")
        return f"{label} ({model})"
    if base.startswith("Qwen3.5-4B"):
        label = "No training, " + (prompt or "plain prompt")
    elif base.startswith("base-pointT-grpo"):
        rest = base[len("base-pointT-grpo"):].split("-ckpt")[0].lstrip("-")
        data = next((v for k, v in DATASETS if rest.startswith(k)), "animal-leg edits v2") if rest else "animal-leg edits v2"
        label = f"RL (GRPO) from the pointing prompt, on {data}" + (f"; {prompt}" if prompt else "")
    else:
        data = next((v for k, v in DATASETS if base.startswith(k)), base.split("-qwen")[0])
        fmt = next((v for k, v in FORMATS.items() if f"-{k}-qwen" in base), "")
        extra = " (LoRA on layers 16-31 only)" if "-L16-31" in base else ""
        label = f"Trained on {data}" + (f", {fmt}" if fmt else "") + extra + (f"; {prompt}" if prompt else "")
    return f"{label} ({model})"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def main(results="results"):
    rows = defaultdict(dict)
    for f in sorted(Path(results).glob("*_summary.json")):
        m = re.match(r"(.+?)_(main|original|gen-.+?)_(think|nothink)_summary$", f.stem)
        if not m:
            continue
        model, tag = m.group(1) + ("+think" if m.group(3) == "think" else ""), m.group(2)
        s = json.loads(f.read_text())
        r = rows[model]
        if tag == "main":
            c = s.get("counting", s["overall"])
            r["vlm_acc"], r["vlm_bias"] = c["accuracy"], c["bias_ratio"]
            an = s.get("by_topic", {}).get("Animals")  # the part-counting arms train on animal legs: in-category
            if an and c.get("n", 0) > an["n"]:
                r["vlm_noanimal"] = (c["accuracy"] * c["n"] - an["accuracy"] * an["n"]) / (c["n"] - an["n"])
                r["vlm_animal"] = an["accuracy"]
            if c.get("pointing_rate"):
                r["pt_rate"], r["vlm_list"], r["vlm_list_bias"] = c["pointing_rate"], c["list_accuracy"], c.get("list_bias")
        elif tag == "original":
            r["orig"] = s.get("counting", s["overall"])["accuracy"]  # 326 counting items, illusions excluded
        elif "T0-count" in tag or "T2-color" in tag:
            k = "t0" if "T0" in tag else "t2"
            roles = s.get("by_role", {})
            r[k + "_can"] = roles.get("canonical", {}).get("accuracy")
            r[k + "_cf"] = roles.get("counterfactual", {}).get("accuracy")
            r[k + "_bias"] = roles.get("counterfactual", {}).get("bias_ratio")
            if s["overall"].get("point_f1") is not None:
                r[k + "_f1"] = s["overall"]["point_f1"]
        elif "R-count" in tag:
            o = s["overall"]
            r["real_acc"], r["real_f1"] = o["accuracy"], o.get("point_f1")
            r["real_list"] = o.get("list_accuracy") if o.get("pointing_rate") else None
        elif "P-count" in tag:
            r["part_acc"], r["part_f1"] = s["overall"]["accuracy"], s["overall"].get("point_f1")
        elif "P-conflict" in tag:
            roles = s.get("by_role", {})
            r["part_can"] = roles.get("canonical", {}).get("accuracy")
            r["part_cf"] = roles.get("counterfactual", {}).get("accuracy")
            r["part_bias"] = roles.get("counterfactual", {}).get("bias_ratio")
        elif "val_conflict" in tag:
            topics = s.get("by_topic", {})
            r["val_c"] = topics.get("e1_val_conflict", s["overall"])["accuracy"]
            r["val_s"] = topics.get("e1_val_shared", {}).get("accuracy")
    # Intermediate checkpoints from tools/ckpt_sweep.sh have only real/val + T0: shown by the sweep, not here.
    rows = {m: r for m, r in rows.items() if not re.search(r"-ckpt\d+-merged", m) or "vlm_acc" in r}
    if not rows:
        print("no results yet")
        return
    head = ["model", "VLMBias cnt acc", "bias", "Orig acc", "Balanced", "T0 can", "T0 cf", "T0 bias",
            "T2 can", "T2 cf", "T2 bias", "Val conflict", "Val shared", "Real count"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for model, r in sorted(rows.items(), key=lambda kv: (kv[0] != "Qwen3.5-4B", kv[0])):
        bal = (r["vlm_acc"] + r["orig"]) / 2 if "vlm_acc" in r and "orig" in r else None
        cells = [r.get("vlm_acc"), r.get("vlm_bias"), r.get("orig"), bal, r.get("t0_can"), r.get("t0_cf"),
                 r.get("t0_bias"), r.get("t2_can"), r.get("t2_cf"), r.get("t2_bias"), r.get("val_c"), r.get("val_s"), r.get("real_acc")]
        lines.append("| " + " | ".join([display(model)] + [pct(c) for c in cells]) + " |")
    if any("pt_rate" in r for r in rows.values()):  # pointing readouts (pointing prompt or point-trained arms)
        ph = ["model", "pointing rate", "VLMBias list-length acc", "list bias", "stated-total acc", "T0 point F1",
              "Real list acc", "Real point F1"]
        lines += ["", "Pointing readouts (counting items):", "", "| " + " | ".join(ph) + " |", "|" + "---|" * len(ph)]
        for model, r in sorted(rows.items()):
            if "pt_rate" in r:
                lines.append("| " + " | ".join([display(model)] + [pct(r.get(k)) for k in
                                                           ("pt_rate", "vlm_list", "vlm_list_bias", "vlm_acc", "t0_f1",
                                                            "real_list", "real_f1")]) + " |")
    if any("part_acc" in r or "part_cf" in r for r in rows.values()):  # real-photo part counting (Pascal-Part legs)
        qh = ["model", "VLMBias animals", "VLMBias excl. animals", "Visible legs acc", "Visible legs point F1",
              "Leg edits can", "Leg edits cf", "Leg edits bias"]
        lines += ["", "Part counting (Pascal-Part legs; part- arms train on animal legs, so read VLMBias excl. animals "
                  "for transfer):", "", "| " + " | ".join(qh) + " |", "|" + "---|" * len(qh)]
        for model, r in sorted(rows.items(), key=lambda kv: (kv[0] != "Qwen3.5-4B", kv[0])):
            if any(k in r for k in ("part_acc", "part_cf")):
                lines.append("| " + " | ".join([display(model)] + [pct(r.get(k)) for k in
                                                           ("vlm_animal", "vlm_noanimal", "part_acc", "part_f1",
                                                            "part_can", "part_cf", "part_bias")]) + " |")
    table = "\n".join(lines)
    print(table)
    (Path(results) / "RESULTS.md").write_text("# Results (thinking off, greedy)\n\n" + table + "\n\n" + __doc__.split("Columns")[1])


if __name__ == "__main__":
    main(*sys.argv[1:])
