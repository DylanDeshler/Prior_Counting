# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.4", "torchvision", "transformers>=5.2.0", "accelerate", "pillow", "numpy", "scikit-learn",
#     "datasets>=3.0", "matplotlib", "qwen-vl-utils", "safetensors",
# ]
# ///
"""Local weight-editing lab (Mac, MPS): Qwen3.5-4B forward passes only, small proxy sets, edits applied in place
and restored exactly. For iterating on directly written weight edits while the GPU is busy.

Scoring: forced direct answer (one forward pass, digit argmax as in tools/interventions.py), plus the logit margin
true - familiar on edited items (more sensitive than accuracy on small sets).
Sets: VLMBias counting items split by SUBJECT into dev / test halves (iterate on dev; test is for the end), the
unedited originals likewise, and real-photo controls that exist locally: held-out non-leg part edits (tests/P3/conflict)
and natural visible legs (tests/P/count).

    from local_lab import Lab
    lab = Lab(data)                    # loads the model and the sets
    lab.run("base")                    # scores the dev sets, logs to reports/weights/local_lab.jsonl
    with lab.edit(lab.adapter_delta(ckpt, scale=2, layers=range(14, 20))):
        lab.run("v2n x2 L14-19")
"""
import contextlib
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import os
torch.set_num_threads(int(os.environ.get("LAB_THREADS", "2")))  # the Mac is shared: keep CPU use low (MPS does the work)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "tools" / "weights"))
from compose_adapter import load as load_adapter  # noqa: E402
from interventions import Engine, Item, local_items, num  # noqa: E402
from probe_vision import Runner  # noqa: E402

LOG = ROOT / "reports" / "weights" / "local_lab.jsonl"


def subject(item_id):
    i = item_id.lower()
    m = re.match(r"([a-z]+?)s?[-_](?:[a-z]+[-_])?\d+[-_]([a-z0-9_]+?)[-_](?:notitle|original|withtitle)", i)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return re.split(r"[-_](?:notitle|original|withtitle)", i)[0]


def half(s):  # stable dev / test assignment by subject
    return "dev" if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2 == 0 else "test"


class Lab:
    def __init__(self, data, n_animals=60, n_other=120, n_orig=80, model="Qwen/Qwen3.5-4B", synth=None):
        from datasets import load_dataset
        self.R = Runner(model); self.eng = Engine(self.R)
        self.lm = self.eng.lm
        rng = np.random.default_rng(0)
        ds = load_dataset("anvo25/vlms-are-biased", split="main")
        orig = load_dataset("anvo25/vlms-are-biased", split="original")
        pools = defaultdict(list)
        for i, (gt, b, t, iid) in enumerate(zip(ds["ground_truth"], ds["expected_bias"], ds["topic"], ds["ID"])):
            if t == "Optical Illusion" or num(gt) is None or num(b) is None or num(gt) >= 10 or num(b) >= 10:
                continue
            pools[(half(subject(iid)), "animals" if t == "Animals" else "other")].append(i)
        self.sets = {}
        for (h, kind), idx in pools.items():
            rng.shuffle(idx)
            if kind == "other":  # round-robin over topics so every topic is represented
                by_t = defaultdict(list)
                for i in idx:
                    by_t[ds[i]["topic"]].append(i)
                idx = [x for grp in zip(*by_t.values()) for x in grp] + [x for v in by_t.values() for x in v]
                idx = list(dict.fromkeys(idx))
            idx = idx[: n_animals if kind == "animals" else n_other]
            self.sets[f"{h}_{kind}"] = [Item(ds[i]["image"], ds[i]["prompt"], num(ds[i]["ground_truth"]), num(ds[i]["expected_bias"]),
                                             "count", ds[i]["topic"], "vlmbias") for i in idx]
        oidx = defaultdict(list)
        for k in range(len(orig)):
            ex = orig[k]
            if ex["topic"] != "Optical Illusion" and num(ex["ground_truth"]) is not None and num(ex["ground_truth"]) < 10:
                oidx[half(subject(ex["ID"]))].append(k)
        for h, idx in oidx.items():
            rng.shuffle(idx)
            self.sets[f"{h}_originals"] = [Item(orig[k]["image"], orig[k]["prompt"], num(orig[k]["ground_truth"]), None, "count",
                                                orig[k]["topic"], "original") for k in idx[:n_orig]]
        for name, pool in (("ctrl_nonleg_parts", "tests/P3/conflict"), ("ctrl_visible_legs", "tests/P/count")):
            if (Path(data) / pool / "records.jsonl").exists():
                self.sets[name] = [it for it in local_items(Path(data), pool, rng, None) if it.kind == "count"]
        if synth and (Path(synth) / "tests/T0/count/records.jsonl").exists():  # real rendered held-out families (local build)
            self.sets["ctrl_synthetic_heldout"] = [it for it in local_items(Path(synth), "tests/T0/count", rng, None) if it.kind == "count"]
        self.saved = {}
        print("sets:", {k: len(v) for k, v in self.sets.items()}, flush=True)

    # ---- weight edits ---------------------------------------------------------------------------------------------
    def module(self, name):
        """'base_model.model.model.language_model.layers.3.mlp.down_proj' (PEFT key) -> the nn.Linear."""
        path = name.split("language_model.", 1)[1]
        m = self.lm
        for p in path.split("."):
            m = m[int(p)] if p.isdigit() else getattr(m, p)
        return m

    def adapter_delta(self, ckpt, scale=1.0, layers=None, modules=None):
        """{module name: dW (fp32)} from a trained/composed adapter, optionally restricted by layer and module substring."""
        _, s, mods = load_adapter(ckpt)
        out = {}
        for name, m in mods.items():
            if layers is not None and m["layer"] not in layers:
                continue
            if modules is not None and not any(x in name for x in modules):
                continue
            out[name] = (scale * s * m["B"], m["A"])  # kept factored; materialized on apply
        return out

    @contextlib.contextmanager
    def edit(self, *deltas):
        """Apply one or more {name: (B, A) or dense dW} edits in place; restore the exact original weights on exit."""
        merged = defaultdict(list)
        for d in deltas:
            for k, v in d.items():
                merged[k].append(v)
        try:
            with torch.no_grad():
                for name, vs in merged.items():
                    lin = self.module(name)
                    self.saved[name] = lin.weight.detach().clone()
                    W = lin.weight.float()
                    for v in vs:
                        W += (v[0].to(W.device) @ v[1].to(W.device)) if isinstance(v, tuple) else v.to(W.device)
                    lin.weight.copy_(W.to(lin.weight.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, W0 in self.saved.items():
                    self.module(name).weight.copy_(W0)
            self.saved.clear()

    # ---- scoring --------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def logits(self, it):
        e, _ = self.eng.enc(it)
        return self.R.model(**e).logits[0, -1].float()

    def score(self, names=None):
        res = {}
        dig = torch.tensor(self.R.digit_ids)
        for name, items in self.sets.items():
            if names is not None and name not in names:
                continue
            ok, fam, margin, mass = [], [], [], []
            for it in items:
                lg = self.logits(it).cpu()
                d = lg[dig]
                pred = int(d.argmax())
                ok.append(pred == it.truth); mass.append(float(torch.softmax(lg, -1)[dig].sum()))
                if it.familiar is not None and it.familiar != it.truth:
                    fam.append(pred == it.familiar); margin.append(float(d[it.truth] - d[it.familiar]))
            res[name] = {"acc": 100 * float(np.mean(ok)), "n": len(ok), "digit_mass": float(np.mean(mass)),
                         "familiar": 100 * float(np.mean(fam)) if fam else None, "margin": float(np.mean(margin)) if margin else None}
        return res

    # ---- cached final states (for readout edits: logits = (W0 + D) h, scored as greedy decoding would) -------------
    @torch.no_grad()
    def final_states(self, items):
        """(H: n x d final post-norm states at the answer position, best non-digit logit per item) in fp32 on CPU."""
        H, ND = [], []
        dig = torch.tensor(self.R.digit_ids)
        for it in items:
            e, _ = self.eng.enc(it)
            out = self.R.model(**e, output_hidden_states=True)
            lg = out.logits[0, -1].float().cpu(); lg[dig] = float("-inf")
            H.append(out.hidden_states[-1][0, -1].float().cpu()); ND.append(float(lg.max()))
        return torch.stack(H), torch.tensor(ND)

    def digit_rows(self):
        return self.R.model.lm_head.weight[self.R.digit_ids].detach().float().cpu()

    def score_readout(self, cache, D):
        """cache: {set: (items, H, ND)}; D: 10 x d correction to the digit rows. Same metrics as score()."""
        W0 = self.digit_rows(); res = {}
        for name, (items, H, ND) in cache.items():
            L = H @ (W0 + D).T
            md, am = L.max(1)
            ok, fam, margin = [], [], []
            for j, it in enumerate(items):
                pred = int(am[j]) if md[j] > ND[j] else -1
                ok.append(pred == it.truth)
                if it.familiar is not None and it.familiar != it.truth:
                    fam.append(pred == it.familiar); margin.append(float(L[j, it.truth] - L[j, it.familiar]))
            res[name] = {"acc": 100 * float(np.mean(ok)), "n": len(ok), "non_digit": 100 * float((md <= ND).float().mean()),
                         "familiar": 100 * float(np.mean(fam)) if fam else None, "margin": float(np.mean(margin)) if margin else None}
        return res

    # ---- gradient of "answer the true count" w.r.t. chosen weights (for low-rank direct writes) ---------------------
    def grad(self, items, names):
        """{module name: sum over items of d CE(true digit) / d W} in fp32 on CPU; only `names` get gradients."""
        lins = {n: self.module(n) for n in names}
        G = {n: torch.zeros(l.weight.shape, dtype=torch.float32) for n, l in lins.items()}
        dig = torch.tensor(self.R.digit_ids, device=self.R.dev)
        for l in lins.values():
            l.weight.requires_grad_(True)
        try:
            for it in items:
                e, _ = self.eng.enc(it)
                with torch.enable_grad():
                    lg = self.R.model(**e).logits[0, -1].float()
                    loss = torch.nn.functional.cross_entropy(lg[dig][None], torch.tensor([it.truth], device=self.R.dev))
                    loss.backward()
                for n, l in lins.items():
                    G[n] += l.weight.grad.float().cpu(); l.weight.grad = None
        finally:
            for l in lins.values():
                l.weight.requires_grad_(False); l.weight.grad = None
        return G

    def lowrank_step(self, G, k, rho):
        """-rho * ||W|| * (rank-k part of G, unit Frobenius norm) per module: a descent step of relative size rho."""
        out = {}
        for n, g in G.items():
            U, S, V = torch.svd_lowrank(g, q=k + 6)
            gk = (U[:, :k] * S[:k]) @ V[:, :k].T
            out[n] = -rho * float(self.module(n).weight.float().norm()) * gk / gk.norm()
        return out

    def log(self, label, r, note="", t=None):
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({"label": label, "note": note, "time": time.strftime("%F %T"), "results": r}) + "\n")
        cells = [f"{k.replace('dev_', '')} {v['acc']:5.1f}" + (f" (m {v['margin']:+.2f})" if v.get("margin") is not None else "")
                 for k, v in r.items() if not k.startswith("test_")]
        print(f"[{0 if t is None else time.time() - t:4.0f}s] {label:42s} " + " | ".join(cells), flush=True)

    def run(self, label, names=None, note=""):
        if names is None:
            names = [k for k in self.sets if not k.startswith("test_")]
        t = time.time()
        r = self.score(names)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({"label": label, "note": note, "time": time.strftime("%F %T"), "results": r}) + "\n")
        cells = []
        for k in names:
            v = r[k]
            cells.append(f"{k.replace('dev_', '')} {v['acc']:5.1f}" + (f" (m {v['margin']:+.2f})" if v["margin"] is not None else ""))
        print(f"[{time.time() - t:4.0f}s] {label:42s} " + " | ".join(cells), flush=True)
        return r
