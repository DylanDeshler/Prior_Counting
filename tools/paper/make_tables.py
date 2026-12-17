# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib", "datasets>=3.0", "pillow"]
# ///
"""LaTeX tables for the report, computed from the per-item result files (answers re-scored with the current parser,
items paired across export versions via legacy_ID, 95% bootstrap intervals; see tools/tricks_report.py).

    uv run tools/paper/make_tables.py [results_dir] [out_dir]      -> paper/tables/*.tex
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import tricks_report as T  # noqa: E402

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
LEG = T.legacy_maps()


def load(name):
    """Per-item rows {key: {ok, fam, topic}} for main (edited) and original splits of a result-file model name."""
    T.MODEL = name
    return T.load(RES, "", "main", LEG), T.load(RES, "", "original", LEG)


def acc(rows, sel=lambda v: True):
    v = [r["ok"] for r in rows.values() if sel(r)]
    return 100 * float(np.mean(v)) if v else float("nan")


def diff(rows, base, sel=lambda v: True):
    ks = [k for k, r in rows.items() if sel(r) and k in base]
    a = np.array([base[k]["ok"] for k in ks], float); b = np.array([rows[k]["ok"] for k in ks], float)
    d, lo, hi = T.boot(100 * (b - a), [T.image_of(k) for k in ks])  # images resampled, not items
    return d, lo, hi, (0.0 if lo > 0 or hi < 0 else 1.0)  # significance: the image-level interval excludes zero


ANIMAL = lambda r: r["topic"] == "Animals"
GRAPH = lambda r: r["topic"] != "Animals"


def fd(v):
    d, lo, hi, p = v
    if lo == hi == d == 0:  # no question changed: an interval is meaningless
        return "$0.0$"
    return f"${d:+.1f}$ \\scriptsize{{[{lo:+.1f}, {hi:+.1f}]}}" + ("$^*$" if p < 0.05 else "")


def row(label, m, o, base_m, base_o):
    return (f"{label} & {acc(m, ANIMAL):.1f} & {acc(m, GRAPH):.1f} & {acc(o):.1f} & "
            f"{fd(diff(m, base_m, ANIMAL))} & {fd(diff(m, base_m, GRAPH))} & {fd(diff(o, base_o))} \\\\")


plain_m, plain_o = load("Qwen3.5-4B")
point_m, point_o = load("Qwen3.5-4B+pointT")

# ---- Table: prompt and input variants (untrained) ---------------------------------------------------------------------
groups = [("Instructions", [("+cot", "Think step by step"), ("+debias", "Ignore what you expect"),
                            ("+cotDebias", "Step by step, ignore what you expect"), ("+describe", "Describe the image, then count")]),
          ("Reasoning and self-checking", [("_think", "Thinking mode"), ("+recount", "Look again (second turn)")]),
          ("Input changes", [("+alias", "Object named ``ITEM''"), ("+flip", "Image upside down"), ("+defam", "Upside down and ``ITEM''"),
                             ("+scan", "Scan four bands (lines drawn)")]),
          ("Pointing", [("+pointT", "Point at each item, then count"), ("+pointDebias", "Point, ignore what you expect"),
                        ("+pointTrecount", "Point, then look again"), ("+pointTdefam", "Point, upside down and ``ITEM''")])]
L = [r"\begin{tabular}{lrrrlll}", r"\toprule",
     r" & \multicolumn{3}{c}{Accuracy (\%)} & \multicolumn{3}{c}{Change vs.\ plain question (points)} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Prompt or input & Animals & Graphics & Originals & Animals & Graphics & Originals \\", r"\midrule",
     f"Plain question & {acc(plain_m, ANIMAL):.1f} & {acc(plain_m, GRAPH):.1f} & {acc(plain_o):.1f} & -- & -- & -- \\\\"]
for head, items in groups:
    L.append(rf"\addlinespace\multicolumn{{7}}{{l}}{{\emph{{{head}}}}} \\")
    for tag, lab in items:
        if tag == "_think":
            T.MODEL = "Qwen3.5-4B"; m, o = T.load(RES, "+think", "main", LEG), T.load(RES, "+think", "original", LEG)
        else:
            m, o = load("Qwen3.5-4B" + tag)
        if m:
            L.append(row(r"\quad " + lab, m, o, plain_m, plain_o))
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "prompts.tex").write_text("\n".join(L) + "\n")

# ---- Table: prior subtraction at decoding (forced direct answers) ------------------------------------------------------
pc = json.loads((RES / "prior_contrast" / "Qwen3.5-4B" / "prior_contrast.json").read_text())
b = pc["baseline"]
L = [r"\begin{tabular}{llrrr}", r"\toprule", r"Prior-only input & $\alpha$ & Animals & Graphics & Originals \\", r"\midrule",
     f"None (direct answer) & -- & {b['vlmbias_animals']['acc']:.1f} & {b['vlmbias_other']['acc']:.1f} & {b['originals']['acc']:.1f} \\\\"]
for prior, lab in (("noimage", "No image"), ("blur", "Image blurred to 32 px"), ("subject", "Text naming the subject")):
    d = pc["priors"][prior]; r = d["by_alpha"][str(d["chosen_alpha"])]
    L.append(f"{lab} & {d['chosen_alpha']:g} & {r['vlmbias_animals']['acc']:.1f} & {r['vlmbias_other']['acc']:.1f} & {r['originals']['acc']:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "decoding.tex").write_text("\n".join(L) + "\n")


# ---- Tables: fine-tuning (data; method) ---------------------------------------------------------------------------------
TRAIN_ROWS = []  # (label, name) of every fine-tuned model, for the per-topic appendix table


def train_table(groups, fname, baselines=True):
    L = [r"\begin{tabular}{lrrrlll}", r"\toprule",
         r" & \multicolumn{3}{c}{Accuracy (\%)} & \multicolumn{3}{c}{Change vs.\ untrained pointing prompt (points)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Training & Animals & Graphics & Originals & Animals & Graphics & Originals \\", r"\midrule"]
    if baselines:
        L += [f"Untrained, plain question & {acc(plain_m, ANIMAL):.1f} & {acc(plain_m, GRAPH):.1f} & {acc(plain_o):.1f} & & & \\\\",
              f"Untrained, pointing prompt & {acc(point_m, ANIMAL):.1f} & {acc(point_m, GRAPH):.1f} & {acc(point_o):.1f} & -- & -- & -- \\\\"]
    for head, items in groups:
        if head:
            L.append(rf"\addlinespace\multicolumn{{7}}{{l}}{{\emph{{{head}}}}} \\")
        else:
            L.append(r"\addlinespace")
        for name, lab in items:
            m, o = load(name)
            if not m:
                print("missing", name); continue
            L.append(row((r"\quad " if head else "") + lab, m, o, point_m, point_o))
            if name not in [n for _, n in TRAIN_ROWS]:
                TRAIN_ROWS.append((lab + (" (" + head.replace("Data: ", "") + ")" if head else ""), name))
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / fname).write_text("\n".join(L) + "\n")


train_table([(None, [("conflict-point-points-qwen3.5-s0-ckpt512-merged", "Synthetic edited objects"),
                     ("neutral-point-points-qwen3.5-s0-ckpt512-merged", "Synthetic objects, no familiar count"),
                     ("real-point-points-qwen3.5-s0-ckpt442-merged", "Real-photo object counts"),
                     ("part2-conflict-point-points-qwen3.5-s0-ckpt222-merged", "Animal-leg photo edits"),
                     ("part3-nonanimal-point-points-qwen3.5-s0-ckpt150-merged", "Other parts, animals held out"),
                     ("part3-noleg-point-points-qwen3.5-s0-ckpt378-merged", "Other parts, legs held out"),
                     ("part3-all-point-points-qwen3.5-s0-ckpt598-merged", "All parts, legs included")])], "train_data.tex")
train_table([("Data: animal-leg photo edits", [("part2-conflict-point-points-qwen3.5-s0-ckpt222-merged", "Supervised, point-list answers"),
                                               ("part2-conflict-count-number-qwen3.5-s0-ckpt222-merged", "Supervised, number answers"),
                                               ("base-pointT-grpo-ckpt200-merged+pointT", "Reinforcement learning (GRPO)")]),
             ("Data: other body parts, animals held out", [("part3-nonanimal-point-points-qwen3.5-s0-ckpt150-merged", "Supervised, point-list answers"),
                                                           ("base-pointT-grpo-part3-nonanimal-point-ckpt200-merged+pointT", "Reinforcement learning (GRPO)")]),
             ("Data: leg edits and synthetic objects", [("composed-legs-plus-synthetic-ckpt1-merged", "Two supervised adapters merged")]),
             ("Data: leg, synthetic and body-part edit pairs", [("adpo-ours-ckpt1-merged", "Preference training (A-DPO)")])], "train_method.tex",
            baselines=False)
print("wrote", OUT)

# ---- Appendix: per-topic accuracy of every prompt variant ---------------------------------------------------------------
TOPICS = ["Animals", "Chess Pieces", "Flags", "Game Boards", "Logos", "Patterned Grid"]
tr = json.loads((ROOT / "reports" / "tricks" / "tricks.json").read_text())["tricks"]
L = [r"\begin{tabular}{l" + "r" * len(TOPICS) + "r}", r"\toprule",
     "Prompt or input & " + " & ".join(t.replace("Patterned Grid", "Grids").replace("Chess Pieces", "Chess").replace("Game Boards", "Boards")
                                       for t in TOPICS) + r" & Originals \\", r"\midrule"]
order = [("", "Plain question")] + [(t.replace("_think", "+think"), lab) for _, items in groups for t, lab in items]
for t, lab in order:
    if t not in tr:
        continue
    r = tr[t]
    L.append(lab + " & " + " & ".join(f"{r['by_topic'].get(tp, float('nan')):.1f}" for tp in TOPICS) + f" & {r['acc_orig']:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "prompts_topics.tex").write_text("\n".join(L) + "\n")

# ---- Appendix: exact prompt wording (answer_parsing.py) -------------------------------------------------------------------
sys.path.insert(0, str(ROOT))
from answer_parsing import PROMPT_SUFFIXES, RECOUNT_FOLLOWUP  # noqa: E402


def tex(s):
    for a, b in (("\\", r"\textbackslash{}"), ("{", r"\{"), ("}", r"\}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ('"', r"\textquotedbl{}")):
        s = s.replace(a, b)
    return s


names = {"point-total": "Point at each item, then count", "direct": "Answer immediately (direct)", "cot": "Think step by step",
         "debias": "Ignore what you expect", "cot-debias": "Step by step, ignore what you expect", "describe": "Describe the image, then count",
         "scan": "Scan four bands", "point-debias": "Point, ignore what you expect"}
L = [r"\begin{tabular}{p{0.24\linewidth}p{0.70\linewidth}}", r"\toprule", r"Variant & Text replacing ``Answer with a number in curly brackets, e.g., \{9\}.'' \\", r"\midrule"]
PART = "\x00"
for k, lab in names.items():
    raw = PROMPT_SUFFIXES[k].strip()
    if "{part}" in raw:  # templated suffix: doubled braces are literal braces; {part} is the counted noun
        raw = raw.replace("{{", "{").replace("}}", "}").replace("{part}", PART)
    L.append(lab + " & " + tex(raw).replace(PART, r"[\emph{counted part}]") + r" \\")
L.append(r"Look again (second turn) & " + tex(RECOUNT_FOLLOWUP) + r" (sent after the model's first answer) \\")
L.append(r"Object named ``ITEM'' & The noun naming the object (\emph{this animal / flag / board / puzzle / car}, \emph{the left shoe}) is replaced by ``ITEM''; the answer instruction is unchanged. \\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "prompt_texts.tex").write_text("\n".join(L) + "\n")
print("wrote appendix tables")


# ---- Appendix: per-topic accuracy of every fine-tuned model -------------------------------------------------------------
L = [r"\begin{tabular}{l" + "r" * (len(TOPICS) + 1) + "}", r"\toprule",
     "Training & " + " & ".join(t.replace("Patterned Grid", "Grids").replace("Chess Pieces", "Chess").replace("Game Boards", "Boards")
                                for t in TOPICS) + r" & Originals \\", r"\midrule"]
for lab, (m, o) in [("Untrained, plain question", (plain_m, plain_o)), ("Untrained, pointing prompt", (point_m, point_o))] + \
                   [(lab, load(name)) for lab, name in TRAIN_ROWS]:
    L.append(lab + " & " + " & ".join(f"{acc(m, lambda r, tp=tp: r['topic'] == tp):.1f}" for tp in TOPICS) + f" & {acc(o):.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "train_topics.tex").write_text("\n".join(L) + "\n")

# ---- Table: removing the familiar count from the activations (forced direct answers, 448 px) ----------------------------
IVD = ROOT / "reports" / "interventions" / "Qwen3.5-4B"
iv = json.loads((IVD / "interventions.json").read_text())
st = json.loads((ROOT / "reports" / "steer" / "Qwen3.5-4B" / "text-a-10_1_3_10_30_100" / "steer.json").read_text())["results"]
L = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Intervention & Animals & Graphics & Originals & Familiar answer (animals) \\", r"\midrule",
     r"\multicolumn{5}{l}{\emph{Steering sample (321 animal, 679 graphics, 154 original items)}} \\"]
sb = st["baseline"]
L.append(f"None & {sb['animals_acc']:.1f} & {sb['other_acc']:.1f} & {sb['canonical_acc']:.1f} & {sb['animals_familiar']:.1f} \\\\")
for l, a in ((20, 10.0), (24, 10.0)):
    r = st[f"L{l}_a{a}"]
    L.append(f"Steering, layer {l}, strength 1$\\times$ & {r['animals_acc']:.1f} & {r['other_acc']:.1f} & {r['canonical_acc']:.1f} & {r['animals_familiar']:.1f} \\\\")
n = iv["eval_sizes"]
L.append(rf"\addlinespace\multicolumn{{5}}{{l}}{{\emph{{Erasure and ablation sample ({n['vlmbias_animals']} animal, {n['vlmbias_other']} graphics, {n['originals']} original items)}}}} \\")
fmt = lambda r: f"{r['vlmbias_animals']['acc']:.1f} & {r['vlmbias_other']['acc']:.1f} & {r['originals']['acc']:.1f} & {r['vlmbias_animals']['familiar']:.1f}"
L.append(f"None & {fmt(iv['baseline'])} \\\\")
L.append(f"LEACE erasure, layers 12, 16, 20, 24 & {fmt(iv['erase']['L12+L16+L20+L24'])} \\\\")
L.append(f"MLP outputs of layers 27--30 set to zero & {fmt(iv['mlp']['0.0'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "activations.tex").write_text("\n".join(L) + "\n")
print("wrote training-topic and activation tables")
