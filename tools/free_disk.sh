#!/usr/bin/env bash
# Free disk on the GPU box without losing results or anything the queue needs. Dry run by default: prints what it
# would delete and how much; pass --yes to delete.
#
#   tools/free_disk.sh            # list
#   tools/free_disk.sh --yes      # delete
#
# Removes (all rebuildable or no longer used):
#   1. runs/composed-*/                        merged composed models whose core suite is done (rebuilt from the recipe)
#   2. optimizer.pt / scheduler.pt / rng_state*.pth / global_step* in checkpoints of FINISHED runs (a run with a merged
#      final model): only needed to resume training; the adapters (adapter_model.safetensors) are kept for analysis
#   3. uv's package cache (uv cache prune)
# Keeps: every run's final merged model (the queue's done-checks and later evals need it), all adapters, results/.
set -uo pipefail
cd "$(dirname "$0")/.."
YES=0; [[ "${1:-}" == --yes ]] && YES=1
total=0
add() {  # path...
  local kb; kb=$(du -sk "$@" 2>/dev/null | awk '{s+=$1} END {print s+0}')
  total=$(( total + kb )); awk -v k="$kb" -v p="$1${2:+ (+$(( $# - 1 )) more)}" 'BEGIN {printf "  %8.1f GB  %s\n", k / 1048576, p}'
  (( YES )) && rm -rf "$@"
}
df -h . | tail -1 | awk '{print "disk: " $3 " used, " $4 " free of " $2}'

echo "1. composed merged models (core suite done):"
for d in runs/composed-*; do
  [[ -d "$d" ]] || continue
  name="$(basename "$d")-ckpt1-merged"
  n=$(ls results/"$name"_{main,original,gen-T0-count,gen-e1-val_conflict+e1-val_shared}_nothink_summary.json 2>/dev/null | wc -l)
  (( n >= 4 )) && add "$d"
done

echo "2. optimizer/scheduler state in checkpoints of finished runs:"
for run in runs/*/; do
  ls -d "$run"v*/checkpoint-*-merged/.complete >/dev/null 2>&1 || continue   # not finished: keep (resumable)
  files=( $(ls -d "$run"v*/checkpoint-[0-9]*/{optimizer.pt,scheduler.pt,rng_state*.pth,global_step*} 2>/dev/null | grep -v -- -merged/) )
  (( ${#files[@]} )) && add "${files[@]}"
done

echo "3. uv package cache:"
c=$(uv cache dir 2>/dev/null); [[ -n "$c" && -d "$c" ]] && { printf '  %s (pruned, not deleted)\n' "$(du -sh "$c" | cut -f1)"; (( YES )) && uv cache prune; }

awk -v k="$total" -v w="$( (( YES )) && echo freed || echo "would be freed (rerun with --yes)")" 'BEGIN {printf "total: %.1f GB %s\n", k / 1048576, w}'
df -h . | tail -1 | awk '{print "disk: " $3 " used, " $4 " free of " $2}'
