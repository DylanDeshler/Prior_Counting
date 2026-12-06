"""Image-swap preference training (A-DPO, arXiv 2510.09887; with mDPO's anchor, arXiv 2406.11839), LoRA on Qwen3.5-4B.

The answer is fixed and the IMAGE changes: for an edited / canonical pair with the same question,
    prefer  y_edit given the edited image   over  y_edit given the canonical image
    prefer  y_canon given the canonical image  over  y_canon given the edited image   (symmetric: keeps the originals)
    L = -log s(b [(lp(y|x_w) - ref(y|x_w)) - (lp(y|x_l) - ref(y|x_l))])  -  log s(b (lp(y|x_w) - ref(y|x_w)))   (anchor)
lp = summed log-probability of the answer tokens ("{5}<|im_end|>"); ref = the same model with the LoRA switched off.
This penalizes answering the same thing whatever the image shows, which count-label SFT and RL did not.

Arms (--arm):
  ours     our own edit pairs (animal legs v2, rendered synthetic families, non-leg parts); VLMBias fully held out
  vlmbias  VLMBias edited items paired with their unedited originals, Animals + Logos only, and only the subjects in the
           TRAIN half (stable hash); Flags, Chess Pieces, Game Boards, Patterned Grid and the other half of the animal /
           logo subjects stay unseen (per-subject held-out metrics come from the per-item results)
Output: runs/adpo-<arm>/v0/checkpoint-final (PEFT adapter); the queue merges and evaluates it.

    .venv-swift/bin/python tools/adpo_train.py --data /data/vlm --arm ours [--steps-per-epoch N] [--lr 1e-5]
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TARGET = r"^(model\.language_model(?=\.).*\.(in_proj_z|in_proj_b|o_proj|gate_proj|up_proj|down_proj|v_proj|in_proj_a|in_proj_qkv|q_proj|out_proj|k_proj))$"


def num(x):
    m = re.fullmatch(r"\{?(\d+)\}?", str(x).strip())
    return int(m.group(1)) if m else None


def half(s):
    return "train" if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2 == 0 else "heldout"


def pairs_ours(data, cap_per_pool):
    """(question, edited image, canonical image, y_edit, y_canon) from pools with canonical / counterfactual pairs."""
    out = {}
    for pool in ("parts/conflict_v2", "e1/conflict", "parts3/conflict"):
        f = data / pool / "records.jsonl"
        if not f.exists():
            print(f"missing {pool}, skipped"); continue
        by = defaultdict(dict)
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("prior") == "count" and isinstance(r.get("answer"), int) and r["answer"] < 10:
                by[r["pair_id"]][r["role"]] = r
        ps = [(d["counterfactual"]["question"], data / d["counterfactual"]["image"], data / d["canonical"]["image"],
               d["counterfactual"]["answer"], d["canonical"]["answer"])
              for d in by.values() if "canonical" in d and "counterfactual" in d
              and d["canonical"]["question"] == d["counterfactual"]["question"]]
        random.Random(0).shuffle(ps)
        out[pool] = ps[:cap_per_pool]
    return out


def vlmbias_key(id_, topic):
    p = id_.lower().split("-")
    name = re.sub(r"[^a-z]", "", p[3]) if len(p) > 3 else ""
    if topic == "Logos":  # originals are e.g. audi_black_convertible; edited items name the brand
        name = re.split(r"[^a-z]", p[3])[0] if len(p) > 3 else ""
    return f"{topic}:{p[1] if len(p) > 1 else ''}:{name}"


def pairs_vlmbias(cap):
    from datasets import load_dataset
    main, orig = load_dataset("anvo25/vlms-are-biased", split="main"), load_dataset("anvo25/vlms-are-biased", split="original")
    originals = {}
    for k in range(len(orig)):
        ex = orig[k]
        if ex["topic"] in ("Animals", "Logos") and num(ex["ground_truth"]) is not None:
            originals.setdefault(vlmbias_key(ex["ID"], ex["topic"]), (ex["image"], num(ex["ground_truth"])))
    ps, keys = [], set()
    for k in range(len(main)):
        ex = main[k]
        if ex["topic"] not in ("Animals", "Logos") or num(ex["ground_truth"]) is None:
            continue
        key = vlmbias_key(ex["ID"], ex["topic"])
        if key not in originals or half(key) != "train":
            continue
        oimg, _ = originals[key]
        y_canon = num(ex["expected_bias"])  # the familiar count for THIS question = what the unedited original shows
        if y_canon is None:
            continue
        ps.append((ex["prompt"], ex["image"], oimg, num(ex["ground_truth"]), y_canon)); keys.add(key)
    random.Random(0).shuffle(ps)
    print(f"VLMBias train subjects: {len(keys)} ({sum(k.startswith('Animals') for k in keys)} animals); pairs {len(ps)}")
    return {"vlmbias": ps[:cap]}, sorted(keys)


class Policy:
    def __init__(self, model_id, r, alpha, device="cuda"):
        self.dev = device
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id)
        base = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                           device_map=device)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        self.model = get_peft_model(base, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGET))
        self.model.print_trainable_parameters()

    def logp(self, question, image, y, grad):
        """Summed log-probability of the answer tokens."""
        img = (Image.open(image) if isinstance(image, (str, Path)) else image).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        full = prompt + "{" + str(y) + "}<|im_end|>"
        enc = self.proc(text=[full], images=[img], return_tensors="pt").to(self.dev)
        n_prompt = self.proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
        with torch.set_grad_enabled(grad):
            logits = self.model(**enc).logits[0, n_prompt - 1:-1].float()
            tgt = enc["input_ids"][0, n_prompt:]
            return torch.log_softmax(logits, -1).gather(1, tgt[:, None]).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--arm", choices=["ours", "vlmbias"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--cap-per-pool", type=int, default=700)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--device", default="cuda", help="cpu for smoke tests (never MPS)")
    ap.add_argument("--out-root", type=Path, default=ROOT / "runs")
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--steps-per-epoch", type=int, default=0, help="smoke tests")
    a = ap.parse_args()
    run = a.out_root / f"adpo-{a.arm}" / "v0"
    final = run / "checkpoint-final"
    if (final / "adapter_model.safetensors").exists():
        print(f"{final} exists; delete it to retrain"); return
    run.mkdir(parents=True, exist_ok=True)
    meta = {}
    if a.arm == "ours":
        pools = pairs_ours(a.data, a.cap_per_pool)
    else:
        pools, meta["train_subjects"] = pairs_vlmbias(a.cap_per_pool * 2)
    triples = []
    for pool, ps in pools.items():
        for q, x_edit, x_canon, y_edit, y_canon in ps:
            triples.append((q, x_edit, x_canon, y_edit))      # the edited count belongs to the edited image
            if y_canon != y_edit:
                triples.append((q, x_canon, x_edit, y_canon))  # and the canonical count to the canonical image
    meta.update({"arm": a.arm, "pairs": {k: len(v) for k, v in pools.items()}, "triples": len(triples), **vars(a)})
    meta["data"], meta["out_root"] = str(meta["data"]), str(meta["out_root"])
    print(json.dumps({k: v for k, v in meta.items() if k != "train_subjects"}), flush=True)
    P = Policy(a.model, a.rank, 2 * a.rank, a.device)
    opt = torch.optim.AdamW([p for p in P.model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * (a.steps_per_epoch or math.ceil(len(triples) / a.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.0, 1 - s / steps))
    rng, log, step = random.Random(1), [], 0
    for ep in range(a.epochs):
        order = list(range(len(triples))); rng.shuffle(order)
        if a.steps_per_epoch:
            order = order[: a.steps_per_epoch * a.accum]
        acc = defaultdict(float)
        for i, j in enumerate(order):
            q, x_w, x_l, y = triples[j]
            with P.model.disable_adapter():
                ref_w, ref_l = P.logp(q, x_w, y, False).detach(), P.logp(q, x_l, y, False).detach()
            lp_w = P.logp(q, x_w, y, True)
            lp_l = P.logp(q, x_l, y, True)
            margin = a.beta * ((lp_w - ref_w) - (lp_l - ref_l))
            loss = -F.logsigmoid(margin) - F.logsigmoid(a.beta * (lp_w - ref_w))
            (loss / a.accum).backward()
            acc["loss"] += float(loss); acc["margin"] += float(margin); acc["chosen_gain"] += float(lp_w - ref_w)
            acc["pref_ok"] += float(lp_w - lp_l > 0); acc["n"] += 1
            if (i + 1) % a.accum == 0 or i + 1 == len(order):
                torch.nn.utils.clip_grad_norm_([p for p in P.model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 10 == 0 or step == steps:
                    row = {"step": step, "of": steps, "epoch": ep, **{k: acc[k] / acc["n"] for k in ("loss", "margin", "chosen_gain", "pref_ok")}}
                    log.append(row); print(json.dumps(row), flush=True); acc = defaultdict(float)
    P.model.save_pretrained(final)
    (run / "adpo_meta.json").write_text(json.dumps(meta, indent=1))
    (run / "adpo_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    print("saved", final)


if __name__ == "__main__":
    sys.exit(main())
