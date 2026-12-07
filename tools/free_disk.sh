#!/usr/bin/env bash
# Free disk on the GPU box without losing results or anything the queue needs. Dry run by default: prints what it
# would delete and how much; pass --yes to delete.
#
#   tools/free_disk.sh                     # list
#   tools/free_disk.sh --yes               # delete 1-3
#   tools/free_disk.sh --merged [--yes]    # also 4: merged model weights of runs whose core suite is done
#
# Removes (all rebuildable or no longer used):
#   1. runs/composed-*/                        merged composed models whose core suite is done (rebuilt from the recipe)
#   2. optimizer.pt / scheduler.pt / rng_state*.pth / global_step* in checkpoints of FINISHED runs (a run with a merged
#      final model): only needed to resume training; the adapters (adapter_model.safetensors) are kept for analysis
#   3. uv's package cache (uv cache prune)
#   4. (--merged only) the weight files of FINISHED runs' merged models (~9 GB each; core suite in results/). The folder,
#      its .complete marker and config stay, plus a .weights_deleted note, so the queue still counts the run as done and
#      never retrains or re-merges it; the real-photo sweep skips such models. Rebuild one with:
#      .venv-swift/bin/swift export --adapters runs/<run>/v*/checkpoint-<N> --merge_lora true
# Keeps: all adapters and results/; without --merged also every run's merged model.
set -uo pipefail
cd "$(dirname "$0")/.."
YES=0; MERGED=0
for a in "$@"; do [[ "$a" == --yes ]] && YES=1; [[ "$a" == --merged ]] && MERGED=1; done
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

if (( MERGED )); then
  echo "4. merged model weights of finished runs (folder and .complete kept):"
  for d in runs/*/v*/checkpoint-*-merged; do
    [[ -f "$d/.complete" && ! -f "$d/.weights_deleted" ]] || continue
    run=$(basename "$(dirname "$(dirname "$d")")"); name="$run-$(basename "$d" | sed 's/checkpoint-/ckpt/')"
    n=$(ls results/"$name"{,+pointT}_{main,original,gen-T0-count,gen-e1-val_conflict+e1-val_shared}_nothink_summary.json 2>/dev/null | wc -l)
    (( n >= 4 )) || { echo "  keeping $d (core suite not complete)"; continue; }
    files=( $(ls "$d"/*.safetensors "$d"/*.bin 2>/dev/null) )
    (( ${#files[@]} )) || continue
    add "${files[@]}"
    (( YES )) && touch "$d/.weights_deleted"
  done
fi

echo "3. uv package cache:"
c=$(uv cache dir 2>/dev/null); [[ -n "$c" && -d "$c" ]] && { printf '  %s (pruned, not deleted)\n' "$(du -sh "$c" | cut -f1)"; (( YES )) && uv cache prune; }

awk -v k="$total" -v w="$( (( YES )) && echo freed || echo "would be freed (rerun with --yes)")" 'BEGIN {printf "total: %.1f GB %s\n", k / 1048576, w}'
df -h . | tail -1 | awk '{print "disk: " $3 " used, " $4 " free of " $2}'
