# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib", "datasets>=3.0", "pillow"]
# ///
"""Cheap-tricks report: every prompt / input trick on the untrained model, compared item by item with the plain and
the pointing prompt on VLMBias (paired via legacy_ID, so runs on the old and the new export pair exactly).

Per trick: counting accuracy on edited items (all, animals, other topics, per topic), familiar-answer rate, accuracy on
unedited originals (guardrail), balanced = mean(edited, originals); the paired difference vs both baselines with a
95% bootstrap interval (whole images resampled: each image appears at 3 resolutions x 2 phrasings); * = the interval excludes 0. Prior-subtraction decoding (forced direct answers,
results/prior_contrast/) is reported against the direct-answer prompt.

    uv run tools/tricks_report.py [results_dir] [out_dir]     -> reports/tricks/{tricks.md, tricks.json, *.png}
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from answer_parsing import extract_answer, matches  # noqa: E402
MODEL = "Qwen3.5-4B"
# tag -> (label, group); groups order the table and the plot
TRICKS = [("", "Plain question", "baseline"), ("+pointT", "Point at each item, then total", "baseline"),
          ("+direct", "Answer immediately (direct)", "instruction"), ("+cot", "Think step by step", "instruction"),
          ("+debias", "Ignore what you expect", "instruction"), ("+cotDebias", "Step by step + ignore expectations", "instruction"),
          ("+think", "Thinking mode", "instruction"), ("+describe", "Describe first, then count", "instruction"),
          ("+recount", "Look again (second turn)", "self-check"), ("+pointTrecount", "Pointing, then look again", "self-check"),
          ("+pointDebias", "Pointing + ignore expectations", "pointing"),
          ("+alias", "Object named ITEM", "defamiliarize"), ("+flip", "Image upside down", "defamiliarize"),
          ("+defam", "Upside down + ITEM", "defamiliarize"), ("+pointTdefam", "Pointing + upside down + ITEM", "defamiliarize"),
          ("+scan", "Scan 4 bands (lines drawn)", "visual cue")]


def num(x):
    m = re.fullmatch(r"\{?(\d+)\}?", str(x).strip())
    return int(m.group(1)) if m else None


def question(prompt):
    """The question sentence only (style suffixes cut), with the object noun normalized (the ITEM alias changes it)."""
    q = re.split(r"(?<=[?.])\s", prompt.strip())[0]
    return re.sub(r"\b(this|left) (animal|flag|board|puzzle|car|shoe|ITEM)\b", r"\1 X", q)


def legacy_maps():
    from datasets import load_dataset
    out = {}
    for split in ("main", "original"):
        ds = load_dataset("anvo25/vlms-are-biased", split=split)
        out[split] = dict(zip(ds["ID"], ds["legacy_ID"]))
    return out


def load(results, tag, split, legacy):
    f = results / (f"{MODEL}_{split}_think.jsonl" if tag == "+think" else f"{MODEL}{tag}_{split}_nothink.jsonl")
    if not f.exists():
        return None
    rows = {}
    seen = defaultdict(int)
    for line in f.open():
        r = json.loads(line)
        if r["topic"] == "Optical Illusion" or not str(r["ground_truth"]).strip().isdigit():  # the harness's counting set
            continue
        key = legacy[split].get(r["ID"], r["ID"])           # new-export ids -> legacy; old ids already are
        if split == "original":                              # duplicated ids in the original split: disambiguate
            q = question(r["prompt"])
            idx = seen[(key, q)]
            seen[(key, q)] += 1
            key = (key, q, idx)
        # scored with the current parser (as tools/rescore_results.py does), not the flag saved at eval time
        pred = extract_answer(r["response"])
        rows[key] = {"ok": bool(matches(pred, r["ground_truth"])),
                     "fam": r["expected_bias"] not in (None, "") and bool(matches(pred, r["expected_bias"])), "topic": r["topic"]}
    return rows


def image_of(key):
    """The image an item belongs to: VLMBias shows each edited image at three resolutions with two phrasings (and some
    with and without a title), so those items are not independent. Keys are legacy ids (originals: (id, question, k))."""
    k = key[0] if isinstance(key, tuple) else key
    k = re.sub(r"_px\d+", "", k)
    k = re.sub(r"_(Q|q)\d+|_prompt\d+", "", k)
    return re.sub(r"_(no|with)title", "", k)


def boot(diff, clusters=None, n=10000, seed=0):
    """Mean difference and 95% bootstrap interval. With clusters, whole images are resampled (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    if not len(d):
        return (float("nan"),) * 3
    if clusters is None:
        m = rng.integers(0, len(d), (n, len(d)))
        s = d[m].mean(1)
    else:
        ids = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
        g = np.array([ids[c] for c in clusters])
        S, N = np.bincount(g, weights=d), np.bincount(g).astype(float)
        m = rng.integers(0, len(S), (n, len(S)))
        s = S[m].sum(1) / N[m].sum(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def mcnemar(a, b):
    lost, gain = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n, k = lost + gain, min(lost, gain)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(results=ROOT / "results", out=ROOT / "reports" / "tricks"):
    results, out = Path(results), Path(out); out.mkdir(parents=True, exist_ok=True)
    legacy = legacy_maps()
    data = {}
    for tag, label, group in TRICKS:
        m, o = load(results, tag, "main", legacy), load(results, tag, "original", legacy)
        if m:
            data[tag] = {"label": label, "group": group, "main": m, "orig": o}
    base = {"plain": data.get(""), "pointing": data.get("+pointT")}
    topics = sorted({v["topic"] for d in data.values() for v in d["main"].values()})
    res = {}
    for tag, d in data.items():
        M = d["main"]
        sub = {"all": list(M), "animals": [k for k in M if M[k]["topic"] == "Animals"], "other": [k for k in M if M[k]["topic"] != "Animals"]}
        r = {"label": d["label"], "group": d["group"], "n_main": len(M),
             **{f"acc_{s}": 100 * float(np.mean([M[k]["ok"] for k in ks])) for s, ks in sub.items()},
             "familiar": 100 * float(np.mean([M[k]["fam"] for k in M])),
             "by_topic": {t: 100 * float(np.mean([M[k]["ok"] for k in M if M[k]["topic"] == t])) for t in topics}}
        O = d["orig"] or {}
        r["acc_orig"] = 100 * float(np.mean([v["ok"] for v in O.values()])) if O else None
        r["balanced"] = (r["acc_all"] + r["acc_orig"]) / 2 if O else None
        for bname, B in base.items():
            if not B or B is d:
                continue
            for s, ks in sub.items():
                ks = [k for k in ks if k in B["main"]]
                a = np.array([B["main"][k]["ok"] for k in ks]); b = np.array([M[k]["ok"] for k in ks])
                mean, lo, hi = boot(100 * (b.astype(float) - a.astype(float)), [image_of(k) for k in ks])
                r[f"d_{s}_vs_{bname}"] = {"d": mean, "lo": lo, "hi": hi, "p": mcnemar(a, b), "n": len(ks),
                                          "sig": bool(lo > 0 or hi < 0)}
            if O and B["orig"]:
                ks = [k for k in O if k in B["orig"]]
                a = np.array([B["orig"][k]["ok"] for k in ks]); b = np.array([O[k]["ok"] for k in ks])
                mean, lo, hi = boot(100 * (b.astype(float) - a.astype(float)), [image_of(k) for k in ks])
                r[f"d_orig_vs_{bname}"] = {"d": mean, "lo": lo, "hi": hi, "p": mcnemar(a, b), "n": len(ks),
                                           "sig": bool(lo > 0 or hi < 0)}
        res[tag] = r
    pc = results / "prior_contrast" / MODEL / "prior_contrast.json"
    contrast = json.loads(pc.read_text()) if pc.exists() else None
    (out / "tricks.json").write_text(json.dumps({"tricks": res, "prior_contrast": contrast}, indent=1))
    write_md(res, contrast, topics, out)
    figures(res, topics, out)
    print(f"{len(res)} conditions; wrote {out}/tricks.md")


def fmt_d(r, key):
    v = r.get(key)
    if not v:
        return "–"
    star = "*" if v.get("sig") else ""
    return f"{v['d']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]{star}"


def write_md(res, contrast, topics, out):
    L = ["# Cheap tricks on the untrained model (Qwen3.5-4B, VLMBias)", "",
         "Edited = VLMBias counting items (n = 1,992); originals = unedited images (guardrail). Differences are paired by item, "
         "with 95% bootstrap intervals over images; * = interval excludes 0.", "",
         "| Trick | Edited | Animals | Other topics | Familiar answer | Originals | Balanced | Other vs plain | Other vs pointing | Originals vs pointing |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for tag, r in res.items():
        o = f"{r['acc_orig']:.1f}" if r["acc_orig"] is not None else "–"
        b = f"{r['balanced']:.1f}" if r["balanced"] is not None else "–"
        L.append(f"| {r['label']} | {r['acc_all']:.1f} | {r['acc_animals']:.1f} | {r['acc_other']:.1f} | {r['familiar']:.1f} | {o} | {b} | "
                 f"{fmt_d(r, 'd_other_vs_plain')} | {fmt_d(r, 'd_other_vs_pointing')} | {fmt_d(r, 'd_orig_vs_pointing')} |")
    L += ["", "## Accuracy by topic", "", "| Trick | " + " | ".join(topics) + " |", "|---|" + "---|" * len(topics)]
    for tag, r in res.items():
        L.append(f"| {r['label']} | " + " | ".join(f"{r['by_topic'].get(t, float('nan')):.1f}" for t in topics) + " |")
    if contrast:
        L += ["", "## Prior-subtraction decoding (forced direct answers; logits(real) - a * logits(prior-only input))", "",
              "| Prior input | chosen a (held-out non-VLMBias) | animals | other topics | originals |", "|---|---|---|---|---|"]
        b = contrast["baseline"]
        L.append(f"| none (direct answer) | – | {b['vlmbias_animals']['acc']:.1f} | {b['vlmbias_other']['acc']:.1f} | {b['originals']['acc']:.1f} |")
        for prior, d in contrast["priors"].items():
            r = d["by_alpha"][str(d["chosen_alpha"])]
            L.append(f"| {prior} | {d['chosen_alpha']} | {r['vlmbias_animals']['acc']:.1f} | {r['vlmbias_other']['acc']:.1f} | {r['originals']['acc']:.1f} |")
    (out / "tricks.md").write_text("\n".join(L) + "\n")


def forest(res, bname, blabel, out, plt):
    base_tag = "+pointT" if bname == "pointing" else ""
    tags = [t for t in res if t != base_tag]
    if not tags:
        return
    fig, axs = plt.subplots(1, 3, figsize=(16, 0.42 * len(tags) + 1.8), sharey=True)
    y = np.arange(len(tags))[::-1]
    for ax, key, title in ((axs[0], f"d_animals_vs_{bname}", "Animals"), (axs[1], f"d_other_vs_{bname}", "Other topics (drawn graphics)"),
                           (axs[2], f"d_orig_vs_{bname}", "Unedited originals (guardrail)")):
        for yi, t in zip(y, tags):
            v = res[t].get(key)
            if not v:
                continue
            col = "#1baf7a" if v["lo"] > 0 else ("#eb6834" if v["hi"] < 0 else "#8a8984")
            ax.errorbar(v["d"], yi, xerr=[[v["d"] - v["lo"]], [v["hi"] - v["d"]]], fmt="o", color=col, ms=5, capsize=3)
        ax.axvline(0, color="#0b0b0b", lw=0.8); ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel(f"change vs {blabel} (points)"); ax.grid(axis="x", color="#e4e3df")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_yticks(y, [res[t]["label"] for t in tags])
    fig.suptitle(f"Every trick vs {blabel} (paired, 95% bootstrap intervals; green / orange = interval excludes 0)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"tricks_forest_vs_{bname}.png", dpi=170); plt.close(fig)


def figures(res, topics, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for bname, blabel in (("pointing", "the pointing prompt"), ("plain", "the plain question")):
        forest(res, bname, blabel, out, plt)

    order = list(res)

    M = np.array([[res[t]["by_topic"].get(tp, np.nan) for tp in topics] + [res[t]["acc_orig"] or np.nan] for t in order])
    fig, ax = plt.subplots(figsize=(1.25 * len(topics) + 4, 0.38 * len(order) + 1.5))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 60 else "#0b0b0b")
    ax.set_xticks(range(len(topics) + 1), topics + ["Originals"], rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(order)), [res[t]["label"] for t in order], fontsize=9)
    ax.set_title("Accuracy by topic (%)", loc="left"); fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout(); fig.savefig(out / "tricks_topics.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
