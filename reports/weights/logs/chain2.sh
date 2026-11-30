#!/bin/bash
# Rounds 4 (rest) - 7, low priority: 2 CPU threads, nice 19. Logs next to this script.
cd ~/Documents/research/vlm
export LAB_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false
L=reports/weights/logs
PY=(nice -n 19 uv run --no-project --with "torch>=2.4" --with torchvision --with "transformers>=5.2.0" --with accelerate --with pillow --with numpy --with scikit-learn --with "datasets>=3.0" --with matplotlib --with qwen-vl-utils --with safetensors python)
for r in r4_gradwrite r5_early r6_sum r7_test; do
  "${PY[@]}" tools/weights/rounds/$r.py > $L/$r.log 2>&1
  nice -n 19 uv run --no-project --with matplotlib python tools/weights/progress.py >> $L/$r.log 2>&1
done
