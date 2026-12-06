# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.4", "torchvision", "transformers>=5.2.0", "accelerate", "pillow", "numpy", "datasets>=3.0",
# ]
# ///
"""Prior-subtraction decoding (VCD, arXiv 2311.16922; post-hoc debias / VDD, arXiv 2403.05262), forced direct answers.

The familiar count is a KNOWLEDGE prior ("dogs have 4 legs") that fires once the subject is recognised, so the contrast
input must keep the subject but drop the countable detail. For every counting item: digit logits on the real image
and on three prior-only inputs, combined as (1 + a) * l_real - a * l_prior:
  - noimage : the same question, no image (generic digit prior)
  - blur    : the image shrunk to 32 px on its long side and scaled back (gist and colours, no countable parts)
  - subject : no image; the question preceded by a text description naming the subject ("Picture: the flag of
              australia.") built only from fields that cannot leak the count (animal species, logo brand, flag
              country without digits, else the generic sub-topic)
Images at native resolution (as in the eval; no 448 px resize). Forced direct answer: direct-style question, "{"
teacher-forced, argmax over the ten digit tokens. The strength a is chosen per prior on held-out NON-VLMBias edit
pairs (tests/P/conflict, tests/T0/count); VLMBias is reported for every a as well.

    uv run tools/prior_contrast.py --data /data/vlm [--model Qwen/Qwen3.5-4B] [--limit N]
    -> results/prior_contrast/<model>/prior_contrast.json
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from answer_parsing import rewrite_prompt  # noqa: E402

ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)
PRIORS = ("noimage", "blur", "subject")


def num(x):
    m = re.fullmatch(r"\{?(\d+)\}?", str(x).strip())
    return int(m.group(1)) if m else None


def vlmbias_subject(ex):
    """A description of the subject that cannot leak the count (see module doc)."""
    p = ex["ID"].lower().split("-")
    t, name = ex["topic"], (p[3] if len(p) > 3 else "")
    words = " ".join(w for w in name.split("_") if w.isalpha())
    if t == "Animals":
        return f"a photo of a {words}"
    if t == "Logos":
        brand = words.split(" ")[0] if words else "a brand"
        return f"the {brand} logo on a {'car' if p[1] == 'car' else 'shoe'}"
    if t == "Flags":
        return f"the flag of {words}" if words else "a flag"
    return f"a {ex['sub_topic']}"


def load_items(data, limit):
    from datasets import load_dataset
    sets = defaultdict(list)
    for split in ("main", "original"):
        ds = load_dataset("anvo25/vlms-are-biased", split=split)
        for k in range(len(ds) if not limit else min(limit, len(ds))):
            ex = ds[k]
            gt, fam = num(ex["ground_truth"]), num(ex["expected_bias"])
            if ex["topic"] == "Optical Illusion" or gt is None or gt >= 10 or (split == "main" and (fam is None or fam >= 10)):
                continue
            name = ("vlmbias_animals" if ex["topic"] == "Animals" else "vlmbias_other") if split == "main" else "originals"
            sets[name].append({"image": ex["image"], "question": ex["prompt"], "truth": gt, "familiar": fam if split == "main" else None,
                               "subject": vlmbias_subject(ex), "topic": ex["topic"]})
    for pool, name in (("tests/P/conflict", "select_leg_edits"), ("tests/T0/count", "select_synthetic")):
        f = Path(data) / pool / "records.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines()[: limit or None]:
            r = json.loads(line)
            if r.get("prior") != "count" or not isinstance(r.get("answer"), int) or r["answer"] >= 10:
                continue
            sets[name].append({"image": Path(data) / r["image"], "question": r["question"], "truth": r["answer"],
                               "familiar": r.get("familiar_answer"), "subject": f"a {str(r.get('family') or 'object').replace('_', ' ')}",
                               "topic": r.get("family")})
    return sets


class Scorer:
    def __init__(self, model_id):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16 if self.dev != "cpu" else torch.float32,
                                                                 device_map=self.dev).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)  # default pixel limits, as in the eval
        tok = self.proc.tokenizer
        self.digits = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]

    @torch.no_grad()
    def digit_logits(self, question, image=None, preface=None):
        q = rewrite_prompt(question, "direct")
        if preface:
            q = f"Picture: {preface}. {q}"
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": q}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                             enable_thinking=False, tokenize=False) + "{"
        enc = self.proc(text=[text], images=[image] if image is not None else None, return_tensors="pt").to(self.dev)
        return self.model(**enc).logits[0, -1, self.digits].float().cpu().numpy()


def blur(img):
    w, h = img.size
    s = 32 / max(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--limit", type=int, default=0, help="items per source (smoke tests)"); ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or ROOT / "results" / "prior_contrast" / Path(a.model.rstrip("/")).name
    out.mkdir(parents=True, exist_ok=True)
    sets = load_items(a.data, a.limit)
    print({k: len(v) for k, v in sets.items()}, flush=True)
    S = Scorer(a.model)
    L = {}  # set -> {"real": n x 10, prior: n x 10}
    for name, items in sets.items():
        rows = defaultdict(list)
        for it in tqdm(items, desc=name, unit="item"):
            img = it["image"] if not isinstance(it["image"], (str, Path)) else Image.open(it["image"])
            img = img.convert("RGB")
            rows["real"].append(S.digit_logits(it["question"], img))
            rows["noimage"].append(S.digit_logits(it["question"]))
            rows["blur"].append(S.digit_logits(it["question"], blur(img)))
            rows["subject"].append(S.digit_logits(it["question"], preface=it["subject"]))
        L[name] = {k: np.stack(v) for k, v in rows.items()}

    def acc(name, prior=None, alpha=0.0):
        lg = L[name]["real"] if prior is None else (1 + alpha) * L[name]["real"] - alpha * L[name][prior]
        pred = lg.argmax(1)
        truth = np.array([it["truth"] for it in sets[name]])
        fam = np.array([it["familiar"] if it["familiar"] is not None else -1 for it in sets[name]])
        r = {"acc": 100 * float((pred == truth).mean()), "n": len(truth)}
        if (fam >= 0).any():
            r["familiar"] = 100 * float((pred == fam)[fam >= 0].mean())
        if name == "vlmbias_other":
            r["by_topic"] = {t: 100 * float(np.mean([pred[i] == truth[i] for i, it in enumerate(sets[name]) if it["topic"] == t]))
                             for t in sorted({it["topic"] for it in sets[name]})}
        return r

    res = {"model": a.model, "sizes": {k: len(v) for k, v in sets.items()}, "baseline": {n: acc(n) for n in L}, "priors": {}}
    sel = [n for n in L if n.startswith("select_")]
    for prior in PRIORS:
        by_a = {str(al): {n: acc(n, prior, al) for n in L} for al in ALPHAS}
        best = max(ALPHAS, key=lambda al: np.mean([by_a[str(al)][n]["acc"] for n in sel]) if sel else 0)
        res["priors"][prior] = {"by_alpha": by_a, "chosen_alpha": best, "chosen_on": sel}
        r = by_a[str(best)]
        print(f"{prior:8s} a={best}: " + " | ".join(f"{n} {r[n]['acc']:.1f}" for n in L), flush=True)
    print("baseline   : " + " | ".join(f"{n} {res['baseline'][n]['acc']:.1f}" for n in L))
    (out / "prior_contrast.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "prior_contrast.json")


if __name__ == "__main__":
    main()
