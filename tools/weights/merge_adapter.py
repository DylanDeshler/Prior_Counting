"""Merge a LoRA adapter (e.g. one written by compose_adapter.py) into Qwen3.5-4B and save a checkpoint the eval suite
can load. CPU is enough (bf16, ~9 GB RAM). Run with the ms-swift env, which has transformers >= 5.9 and peft:

    .venv-swift/bin/python tools/weights/merge_adapter.py <adapter dir> <out dir> [base model]
"""
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

adapter, out = Path(sys.argv[1]), Path(sys.argv[2])
base = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3.5-4B"
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu")
before = {k: v.clone() for k, v in model.state_dict().items() if "language_model.layers.20.mlp.down_proj" in k}
model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
after = {k: v for k, v in model.state_dict().items() if k in before}
changed = sum(int(not torch.equal(before[k], after[k])) for k in before)
if not changed:
    sys.exit("merge changed nothing in layer 20's MLP: adapter keys did not match the model")
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out)
AutoProcessor.from_pretrained(base).save_pretrained(out)
(out / ".complete").touch()
print(f"merged {adapter} -> {out}")
