# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "safetensors", "numpy"]
# ///
"""Write a new LoRA adapter by editing trained ones directly in weight space (CPU, exact, no base model needed).

    dW' = scale * (dW_src - c * dW_sub)        per module, with c = <dW_src, dW_sub>_F / ||dW_sub||_F^2 (projection)
          restricted to --layers, optionally truncated to its top --rank singular directions

Exact: the result is written as a LoRA of rank r_src + r_sub (B' = [s B_src, -c s B_sub], A' = [A_src; A_sub]) or,
with --rank, of rank k from an SVD of the small factors. lora_alpha = r, so the scale is 1 and B' A' = dW'.

    uv run tools/weights/compose_adapter.py --src <ckpt dir> [--sub <ckpt dir>] [--scale 1.0] [--layers 14-19 | 0-13,20-31]
                                            [--rank K] --out <new adapter dir>
Example (leg edits v2 minus its natural-legs component, x2):
    --src runs/part2-conflict-point-points-qwen3.5-s0/v0-*/checkpoint-222 --sub runs/part-neutral-point-points-qwen3.5-s0/v0-*/checkpoint-104 --scale 2
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

KEY = re.compile(r"^(.*layers\.(\d+)\.[\w.]+?)\.lora_([AB])(?:\.default)?\.weight$")


def load(ckpt):
    ckpt = Path(ckpt)
    cfg = json.loads((ckpt / "adapter_config.json").read_text())
    s = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    mods = {}
    for k, v in load_file(str(ckpt / "adapter_model.safetensors")).items():
        m = KEY.match(k)
        if m:
            mods.setdefault(m.group(1), {"layer": int(m.group(2))})[m.group(3)] = v.float()
    return cfg, s, mods


def inner(B1, A1, B2, A2):
    return float(torch.trace((B1.T @ B2) @ (A2 @ A1.T)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--sub"); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--layers", help="inclusive ranges, e.g. 14-19 or 0-13,20-31; default all"); ap.add_argument("--rank", type=int)
    ap.add_argument("--plus", action="append", default=[],
                    help="add another adapter: CKPT[:scale[:layer ranges]], e.g. runs/x/v0/checkpoint-512:1.25 (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg, s1, src = load(a.src)
    sub = load(a.sub) if a.sub else None
    keep = None
    if a.layers:
        keep = set()
        for part in a.layers.split(","):
            lo, hi = map(int, part.split("-")); keep |= set(range(lo, hi + 1))
    out, report, n_src2, n_out2 = {}, {"coef": {}}, 0.0, 0.0
    PLUS = {}
    rmax = 0
    for name, m in src.items():
        B, A = s1 * m["B"], m["A"]
        n_src2 += inner(B, A, B, A)
        if keep is not None and m["layer"] not in keep:
            if not a.plus:
                continue
            B, A = B[:, :0], A[:0]  # --layers restricts only the source; --plus adapters still apply here
        if sub and name in sub[2] and B.shape[1]:
            Bs, As = sub[1] * sub[2][name]["B"], sub[2][name]["A"]
            c = inner(B, A, Bs, As) / max(inner(Bs, As, Bs, As), 1e-12)
            report["coef"][name] = c
            B, A = torch.cat([B, -c * Bs], 1), torch.cat([A, As], 0)
        B = a.scale * B
        for spec in a.plus:  # task arithmetic: dW += scale * dW_other, exact (factors concatenated)
            path, *rest = spec.split(":")
            ps = float(rest[0]) if rest else 1.0
            pk = None
            if len(rest) > 1:
                pk = set()
                for part in rest[1].split(","):
                    lo_, hi_ = map(int, part.split("-")); pk |= set(range(lo_, hi_ + 1))
            _, so, other = PLUS.setdefault(path, load(path))
            if name in other and (pk is None or m["layer"] in pk):
                B, A = torch.cat([B, ps * so * other[name]["B"]], 1), torch.cat([A, other[name]["A"]], 0)
        if not B.shape[1]:
            continue
        if a.rank:  # top-k singular directions of B A, from QR of the factors
            Qb, Rb = torch.linalg.qr(B); Qa, Ra = torch.linalg.qr(A.T)
            U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
            k = min(a.rank, len(S))
            B, A = Qb @ U[:, :k] * S[:k], (Qa @ Vh.T[:, :k]).T
        n_out2 += inner(B, A, B, A)
        out[name] = (B, A)
        rmax = max(rmax, B.shape[1])
    # one rank for all modules (PEFT needs a single r): zero-pad narrower factors
    tensors = {}
    for name, (B, A) in out.items():
        r = B.shape[1]
        if r < rmax:
            B = torch.cat([B, B.new_zeros(B.shape[0], rmax - r)], 1); A = torch.cat([A, A.new_zeros(rmax - r, A.shape[1])], 0)
        tensors[f"{name}.lora_A.weight"] = A.contiguous().to(torch.float32)
        tensors[f"{name}.lora_B.weight"] = B.contiguous().to(torch.float32)
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(od / "adapter_model.safetensors"))
    new_cfg = dict(cfg, r=rmax, lora_alpha=float(rmax), use_rslora=False, lora_dropout=0.0)
    (od / "adapter_config.json").write_text(json.dumps(new_cfg, indent=1))
    cs = list(report["coef"].values())
    report.update({"src": a.src, "sub": a.sub, "plus": a.plus, "scale": a.scale, "layers": a.layers, "rank": rmax, "modules": len(out),
                   "norm_src": n_src2 ** 0.5, "norm_out": n_out2 ** 0.5,
                   "coef_median": float(torch.tensor(cs).median()) if cs else None})
    (od / "compose.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {od}: {len(out)} modules, rank {rmax}, norm {n_out2 ** 0.5:.3f} (source {n_src2 ** 0.5:.3f})"
          + (f", median projection coef {report['coef_median']:.3f}" if cs else ""))


if __name__ == "__main__":
    sys.exit(main())
