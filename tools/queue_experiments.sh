#!/usr/bin/env bash
# Run the experiment queue unattended, in order, until it is done or the machine goes down.
#
#   tools/queue_experiments.sh [data_dir]          # default /data/vlm
#
# Rerun the same command any time (e.g. the next day): finished jobs are skipped, an interrupted arm
# resumes from its last checkpoint, and an interrupted eval resumes per question. A failing job is logged
# and the queue moves on (rerunning retries it). Every GPU step waits for free memory (shared GPU).
#
# Job types:
#   train <arm> <format> <seed>      train a LoRA arm, merge, evaluate on the core suite (plain prompts)
#   eval  <model> <prompt-style>     core suite with a prompt variant; <model> is "base" or a run name
#                                    (e.g. conflict-point-points-qwen3.5-s0); styles: point, point-total, direct
#   real-sweep                       real-photo tests (tests/R/count, tests/P/count, tests/P/conflict, tests/P3/conflict) for the base
#                                    model (plain and point-then-total prompts) and every trained arm lacking them
#   prompt <model> <style>           prompt study: VLMBias main + original only; styles cot, debias, cot-debias,
#                                    point-debias, describe, scan, alias, flip, defam, point-defam, recount, point-recount
#                                    (answer_parsing), or think (thinking mode). recount styles need the first-turn results.
#   rl <start> [arm]                 GRPO (tools/train_rl.sh): "base" = base + point-then-total prompt, or a run name;
#                                    optional RL data arm (default part2-conflict-point)
#   interventions <model>            inference-only fixes: mid-layer count readout, LEACE erasure of the familiar count,
#                                    late-MLP scaling, with non-bias controls (tools/interventions.py)
#   steer <model>                    activation steering along a "true count vs familiar" direction (tools/steer_count.py)
#   train <arm> <format> <seed> late LoRA on language-model layers 16-31 only (run name gets -L16-31)
#   diagnose <run>                   per-item diagnosis, untrained vs <run> on items the untrained model gets wrong and
#                                    <run> gets right: attention to image vs subject words, knockouts, logit
#                                    attribution, activation patching (tools/diagnose_items.py)
#   probe <model>                    interpretability (tools/probe_vision.py): leg probe on image tokens, added-leg
#                                    scores, logit lens, saliency; <model> is "base" or a run name
#   composed <name>                  an adapter written directly in weight space from the trained adapters under runs/:
#                                    compose_recipe <name> (below) is the tools/weights/compose_adapter.py recipe, @<run> = that
#                                    run's evaluated checkpoint. Composed into composed/<name>/ and merged on the CPU into
#                                    runs/composed-<name>/v0/checkpoint-1-merged, then the core suite (plain prompts)
#   adpo <arm>                       image-swap preference training (tools/adpo_train.py; arms: ours = our edit pairs,
#                                    VLMBias held out; vlmbias = half the VLMBias animal/logo subjects with their originals),
#                                    merged into runs/adpo-<arm>/v0/checkpoint-1-merged, core suite, merged model deleted
#   contrast <model>                 prior-subtraction decoding, forced direct answers (tools/prior_contrast.py; "base")
#   sweep <run>                      overfitting check: accuracy at 25/50/75/100% of training on held-out real
#                                    photos (real/val) and held-out synthetic families (tools/ckpt_sweep.sh)
# The real-photo counting pool is built first, on its own (it needs a lot of RAM; running it next to a
# vLLM/training job froze the machine), then skipped on later runs.
# Log: <data_dir>/reports/logs/queue_<timestamp>.log   Results: results/RESULTS.md, results/report.tar.gz
set -uo pipefail
DATA=${1:-/data/vlm}
BASE=Qwen/Qwen3.5-4B
cd "$(dirname "$0")/.."
source tools/common.sh
start_log "$DATA" queue

# Ordered by the pointing hypotheses (PROGRESS.md §5.0), revised 2026-11-09 after C-point: synthetic point
# training fixed synthetic counting but did not transfer to VLMBias, so real-photo pointing runs next.
#   mechanism  - base with a pointing prompt that must end in a stated total (done)
#   H3b        - point-then-count training: C-point (done), then real-photo pointing (real-point, no synthetic)
#   H3c        - distillation: direct answers of mixed-format arms (half pointing, half plain number)
#   every new arm gets a checkpoint sweep (overfitting check), then the rest of the 2x2, controls, seeds.
# Pure point arms skip the forced-direct eval: C-point ignored "number only" and pointed anyway.
JOBS=(
  "eval  base                                   point-total"
  "eval  base                                   direct"
  "train conflict-point  points 0"
  "eval  conflict-point-points-qwen3.5-s0       direct"
  "train real-point      points 0"
  "sweep real-point-points-qwen3.5-s0"
  "train part-conflict-point points 0"
  "sweep part-conflict-point-points-qwen3.5-s0"
  "train part-neutral-point  points 0"
  "train part-conflict-count number 0"
  "real-sweep"
  "probe base"
  "train part2-conflict-point points 0"
  "train part2-conflict-count number 0"
  "probe part-conflict-point-points-qwen3.5-s0"
  "probe part2-conflict-point-points-qwen3.5-s0"
  "real-sweep"
  "prompt base                                  cot"
  "prompt base                                  debias"
  "prompt base                                  cot-debias"
  "prompt base                                  point-debias"
  "prompt base                                  think"
  "prompt part-conflict-point-points-qwen3.5-s0 debias"
  "probe base"
  "probe part2-conflict-point-points-qwen3.5-s0"
  "train part2-conflict-point points 0 late"
  "probe part2-conflict-point-points-qwen3.5-s0-L16-31"
  "diagnose part2-conflict-point-points-qwen3.5-s0"
  "interventions base"
  "interventions base readout_iid"
  "composed legsv2-x1"
  "composed legs-plus-synthetic"
  "composed legsL0-23-plus-synthetic-x1.25"
  "composed legsP-plus-syntheticP"
  "composed legsP-L0-23-plus-syntheticP-x1.25"
  "prompt base                                  defam"
  "prompt base                                  alias"
  "prompt base                                  flip"
  "prompt base                                  recount"
  "prompt base                                  point-recount"
  "prompt base                                  describe"
  "prompt base                                  scan"
  "prompt base                                  point-defam"
  "contrast base"
  "adpo  ours"
  "adpo  vlmbias"
  "rl    base"
  "train part3-nonanimal-point points 0"
  "train part3-noleg-point     points 0"
  "train part3-all-point       points 0"
  "rl    base part3-nonanimal-point"
  "steer base"
  "steer part2-conflict-point-points-qwen3.5-s0"
  "train real-mixed      mixed  0"
  "eval  real-mixed-mixed-qwen3.5-s0            direct"
  "sweep real-mixed-mixed-qwen3.5-s0"
  "train real-count      number 0"
  "real-sweep"
  "train neutral-point   points 0"
  "sweep neutral-point-points-qwen3.5-s0"
  "train conflict-mixed  mixed  0"
  "eval  conflict-mixed-mixed-qwen3.5-s0        direct"
  "eval  conflict-mixed-mixed-qwen3.5-s0        point-total"
  "sweep conflict-mixed-mixed-qwen3.5-s0"
  "train neutral-mixed   mixed  0"
  "eval  neutral-mixed-mixed-qwen3.5-s0         direct"
  "eval  conflict-count-number-qwen3.5-s0       direct"
  "real-sweep"
  "train neutral-count   number 0"
  "train neutral-list    list   0"
  "train dice-only       number 0"
  "train C-L0            number 0"
  "real-sweep"
  "train real-point      points 1"
  "train real-mixed      mixed  1"
  "train conflict-point  points 1"
  "train conflict-mixed  mixed  1"
  "train conflict-count  number 1"
  "train neutral-point   points 1"
  "train neutral-mixed   mixed  1"
  "train neutral-count   number 1"
  "train real-point      points 2"
  "train real-mixed      mixed  2"
  "train conflict-point  points 2"
  "train conflict-mixed  mixed  2"
  "train conflict-count  number 2"
  "train neutral-point   points 2"
  "train neutral-mixed   mixed  2"
  "train neutral-count   number 2"
  "train part2-conflict-point points 1"
  "train part2-conflict-point points 2"
)

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: run this on the GPU box"; exit 1; }
echo "data dir: $DATA   jobs: ${#JOBS[@]}   log: $LOG"
uv sync

# Real-photo counting pool: build it before any GPU job, never alongside one (see above). A failure is
# logged and the queue continues without the real-photo jobs; rerunning retries the build.
if [[ ! -f "$DATA/tests/R/count/records.jsonl" ]]; then
  step "build the real-photo counting pool (CPU only, before the GPU jobs)"
  uv run python -m datagen --data "$DATA" build real || echo "WARNING: real-photo pool build failed; real-photo jobs will be skipped"
fi
# Real-photo part counting (Pascal-Part legs): downloads ~1.4 GB once, CPU only, before the GPU jobs.
if [[ ! -f "$DATA/tests/P/conflict/records.jsonl" ]]; then
  step "build the real-photo part-counting pools (Pascal-Part; CPU only, before the GPU jobs)"
  uv run python -m datagen --data "$DATA" build parts || echo "WARNING: part-counting build failed; part- jobs will be skipped"
fi
# v2 leg pairs (add-heavy, foot points; parts.build_v2): CPU only, uses the Pascal-Part sources above.
if [[ -f "$DATA/tests/P/conflict/records.jsonl" && ! -f "$DATA/parts/conflict_v2/records.jsonl" ]]; then
  step "build the v2 leg edit pairs (CPU only)"
  uv run python -m datagen --data "$DATA" build parts2 || echo "WARNING: v2 leg pairs failed; part2- jobs will be skipped"
fi
# v3 part pairs (wheels, wings, arms, ears, horns; parts.build_v3): CPU only.
if [[ -f "$DATA/tests/P/conflict/records.jsonl" && ! -f "$DATA/parts3/conflict/records.jsonl" ]]; then
  step "build the v3 part pairs (non-leg parts; CPU only)"
  uv run python -m datagen --data "$DATA" build parts3 || echo "WARNING: v3 part pairs failed; part3- jobs will be skipped"
fi
# Re-export when an export layout changed (fast; train files of existing arms stay byte-identical):
# the held-out real-photo validation set (real/val, the validation loss of every arm) and real-only arms.
if [[ ! -f "$DATA/real/val/records.jsonl" || ! -f "$DATA/exports/conflict-mixed/qwen3.5/mixed/train.jsonl" \
      || ( -f "$DATA/parts/conflict_v2/records.jsonl" && ! -f "$DATA/exports/part2-conflict-point/qwen3.5/points/train.jsonl" ) \
      || ( -f "$DATA/parts3/conflict/records.jsonl" && ! -f "$DATA/exports/part3-nonanimal-point/qwen3.5/points/train.jsonl" ) \
      || ( -f "$DATA/exports/part-conflict-point/qwen3.5/points/train_rl.jsonl" \
           && ! $(head -c 4000 "$DATA/exports/part-conflict-point/qwen3.5/points/train_rl.jsonl" | grep -c unit_size) -gt 0 ) ]]; then
  step "export training data"
  uv run python -m datagen --data "$DATA" export || echo "WARNING: export failed"
fi

# Recipes for "composed" jobs (local search, PROGRESS.md §3.2n): @<run> -> runs/<run>/v*/checkpoint-N (the evaluated one)
compose_recipe() {  # portable (no associative arrays: macOS ships bash 3.2)
  case $1 in
    legsv2-x1) echo "--src @part2-conflict-point-points-qwen3.5-s0" ;;
    legs-plus-synthetic) echo "--src @part2-conflict-count-number-qwen3.5-s0 --plus @conflict-count-number-qwen3.5-s0:1.0" ;;
    legsL0-23-plus-synthetic-x1.25) echo "--src @part2-conflict-count-number-qwen3.5-s0 --layers 0-23 --plus @conflict-count-number-qwen3.5-s0:1.25" ;;
    legsP-plus-syntheticP) echo "--src @part2-conflict-point-points-qwen3.5-s0 --plus @conflict-point-points-qwen3.5-s0:1.0" ;;
    legsP-L0-23-plus-syntheticP-x1.25) echo "--src @part2-conflict-point-points-qwen3.5-s0 --layers 0-23 --plus @conflict-point-points-qwen3.5-s0:1.25" ;;
  esac
}
merged_of() { local m; m=$(ls -d runs/"$1"/v*/checkpoint-*-merged/.complete 2>/dev/null | sort -V | tail -1); [[ -n "$m" ]] && dirname "$m"; }
summaries() {  # number of core-suite summaries for a result-file model name
  ls results/"$1"_{main,original,gen-T0-count,gen-e1-val_conflict+e1-val_shared}_nothink_summary.json 2>/dev/null | wc -l
}

declare -a STATUS
status() {  # progress at a glance, including the job that is running right now
  { printf '%s\n' "${STATUS[@]}"; [[ -n "${1:-}" ]] && echo "$1"; } > "$DATA/reports/queue_status.txt"
}
for job in "${JOBS[@]}"; do
  read -r KIND A B C D <<< "$job"
  t0=$(date +%s)
  status "RUNNING since $(date '+%F %T'): $job"
  if [[ "$KIND" == real-sweep ]]; then
    step "real-photo tests for every model that lacks them"
    rc=0; n=0
    for TEST in R/count P/count P/conflict P3/conflict; do
      [[ -f "$DATA/tests/$TEST/records.jsonl" ]] || continue
      TAG="gen-${TEST/\//-}"
      for spec in "Qwen/Qwen3.5-4B|default|Qwen3.5-4B" "Qwen/Qwen3.5-4B|point-total|Qwen3.5-4B+pointT" \
                  $(for m in runs/*/v*/checkpoint-*-merged/.complete; do [[ -f "$m" ]] || continue; d=$(dirname "$m");
                      [[ -f "$d/.weights_deleted" ]] && continue  # freed by tools/free_disk.sh --merged
                      r=$(basename "$(dirname "$(dirname "$d")")"); echo "$d|default|$r-$(basename "$d" | sed 's/checkpoint-/ckpt/')"; done); do
        IFS='|' read -r MODEL STYLE NAME <<< "$spec"
        [[ -f "results/${NAME}_${TAG}_nothink_summary.json" ]] && continue
        wait_for_gpu 16 || { rc=1; continue; }
        uv run run_vlms_are_biased.py --model "$MODEL" --records "$DATA/tests/$TEST" --prompt-style "$STYLE" \
          --max-new-tokens "${EVAL_MAX_TOKENS:-4096}" --output-dir results --gpu-memory-utilization "$(eval_gpu_util)" || rc=1
        n=$(( n + 1 ))
      done
    done
    tag="real-sweep ($n evals)"
  elif [[ "$KIND" == prompt ]]; then
    STYLE=$B tag="prompt $A +$B"
    if [[ "$A" == base ]]; then MODEL=$BASE NAME="Qwen3.5-4B"
    else
      MODEL=$(merged_of "$A")
      [[ -n "$MODEL" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
      NAME="$A-$(basename "$MODEL" | sed 's/checkpoint-/ckpt/')"
    fi
    if [[ "$STYLE" == think ]]; then ARGS=(--thinking --max-new-tokens "${EVAL_MAX_TOKENS_THINK:-8192}"); SUFFIX=think; T=""
    else
      T=$(python3 -c "import sys; sys.path.insert(0, '.'); from answer_parsing import STYLE_TAG; print(STYLE_TAG['$STYLE'])") \
        || { STATUS+=("$tag: unknown style"); continue; }
      ARGS=(--prompt-style "$STYLE" --max-new-tokens "${EVAL_MAX_TOKENS:-4096}"); SUFFIX=nothink
    fi
    if [[ -f "results/${NAME}${T}_main_${SUFFIX}_summary.json" && -f "results/${NAME}${T}_original_${SUFFIX}_summary.json" ]]; then
      STATUS+=("$tag: already done"); continue
    fi
    step "$tag"
    rc=0
    for SPLIT in main original; do
      wait_for_gpu 16 || { rc=1; break; }
      uv run run_vlms_are_biased.py --model "$MODEL" --split "$SPLIT" "${ARGS[@]}" --output-dir results \
        --gpu-memory-utilization "$(eval_gpu_util)" || rc=1
    done
  elif [[ "$KIND" == rl ]]; then
    tag="rl $A"
    if [[ "$A" == base ]]; then R=base-pointT-grpo; T=+pointT
      [[ -n "${B:-}" && "$B" != part2-conflict-point ]] && R="$R-$B"
    else
      [[ -n "$(merged_of "$A")" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
      R="$A-grpo"; T=""
    fi
    m=$(merged_of "$R")
    if [[ -n "$m" ]] && (( $(summaries "$R-$(basename "$m" | sed 's/checkpoint-/ckpt/')$T") >= 4 )); then
      STATUS+=("$tag: already done"); continue
    fi
    step "$tag"
    tools/train_rl.sh "$DATA" "$A" ${B:+"$B"}; rc=$?
  elif [[ "$KIND" == probe ]]; then
    tag="probe $A"
    if [[ "$A" == base ]]; then MODEL=$BASE NAME=Qwen3.5-4B
    else
      MODEL=$(merged_of "$A")
      [[ -n "$MODEL" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
      NAME="$A-$(basename "$MODEL" | sed 's/checkpoint-/ckpt/')"
    fi
    grep -q '"probe_version": 2' "$DATA/reports/probe/$NAME/probe.json" 2>/dev/null && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    wait_for_gpu 16 || { STATUS+=("$tag: GPU busy"); continue; }
    uv run tools/probe_vision.py --data "$DATA" --model "$MODEL"; rc=$?
  elif [[ "$KIND" == interventions ]]; then
    tag="interventions $A"
    if [[ "$A" == base ]]; then MODEL=$BASE NAME=Qwen3.5-4B
    else
      MODEL=$(merged_of "$A")
      [[ -n "$MODEL" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
      NAME="$A-$(basename "$MODEL" | sed 's/checkpoint-/ckpt/')"
    fi
    OUTF=interventions.json; ONLY=()
    if [[ -n "${B:-}" ]]; then OUTF="interventions_${B}.json"; ONLY=(--only "$B"); tag="$tag ($B)"; fi
    [[ -f "$DATA/reports/interventions/$NAME/$OUTF" ]] && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    wait_for_gpu 16 || { STATUS+=("$tag: GPU busy"); continue; }
    uv run tools/interventions.py --data "$DATA" --model "$MODEL" ${ONLY[@]+"${ONLY[@]}"}; rc=$?
  elif [[ "$KIND" == diagnose ]]; then
    tag="diagnose $A"
    MODEL=$(merged_of "$A")
    [[ -n "$MODEL" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
    NAME="$A-$(basename "$MODEL" | sed 's/checkpoint-/ckpt/')"
    [[ -f "$DATA/reports/diagnose/$NAME/diagnose.json" ]] && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    wait_for_gpu 24 || { STATUS+=("$tag: GPU busy"); continue; }   # two 4B models in memory
    uv run tools/diagnose_items.py --data "$DATA" --clean "$MODEL"; rc=$?
  elif [[ "$KIND" == steer ]]; then
    tag="steer $A"
    if [[ "$A" == base ]]; then MODEL=$BASE NAME=Qwen3.5-4B
    else
      MODEL=$(merged_of "$A")
      [[ -n "$MODEL" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
      NAME="$A-$(basename "$MODEL" | sed 's/checkpoint-/ckpt/')"
    fi
    [[ -f "$DATA/reports/steer/$NAME/text-a-10_1_3_10_30_100/steer.json" ]] && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    wait_for_gpu 16 || { STATUS+=("$tag: GPU busy"); continue; }
    uv run tools/steer_count.py --data "$DATA" --model "$MODEL"; rc=$?
  elif [[ "$KIND" == sweep ]]; then
    tag="sweep $A"
    [[ -n "$(merged_of "$A")" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
    step "$tag"
    tools/ckpt_sweep.sh "$DATA" "$A"; rc=$?
  elif [[ "$KIND" == composed ]]; then
    tag="composed $A"; MODEL="runs/composed-$A/v0/checkpoint-1-merged"
    RECIPE=$(compose_recipe "$A"); [[ -n "$RECIPE" ]] || { STATUS+=("$tag: unknown recipe"); continue; }
    (( $(summaries "composed-$A-ckpt1-merged") >= 4 )) && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    rc=0
    if [[ ! -f "composed/$A/adapter_model.safetensors" ]]; then
      args=()
      for w in $RECIPE; do  # @<run>[:scale] -> that run's evaluated checkpoint
        if [[ "$w" == @* ]]; then
          run=${w#@}; suffix=""; [[ "$run" == *:* ]] && { suffix=":${run#*:}"; run=${run%%:*}; }
          m=$(merged_of "$run"); [[ -n "$m" ]] || { echo "composed $A: $run has no merged checkpoint"; rc=1; break; }
          w="${m%-merged}$suffix"
        fi
        args+=("$w")
      done
      (( rc == 0 )) && { uv run tools/weights/compose_adapter.py "${args[@]}" --out "composed/$A" || rc=1; }
    fi
    if (( rc == 0 )) && [[ ! -f "$MODEL/.complete" ]]; then
      PYTHONNOUSERSITE=1 .venv-swift/bin/python tools/weights/merge_adapter.py "composed/$A" "$MODEL" || rc=1
    fi
    if (( rc == 0 )) && wait_for_gpu 16; then EVAL_GPU_UTIL=$(eval_gpu_util) tools/eval_suite.sh "$DATA" "$MODEL"; rc=$?
    else rc=1; fi
    # ~9 GB; rebuilt from the recipe if ever needed (the done-check reads results/, not the model)
    (( rc == 0 )) && (( $(summaries "composed-$A-ckpt1-merged") >= 4 )) && rm -rf "runs/composed-$A"
  elif [[ "$KIND" == adpo ]]; then
    tag="adpo $A"; MODEL="runs/adpo-$A/v0/checkpoint-1-merged"
    (( $(summaries "adpo-$A-ckpt1-merged") >= 4 )) && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    rc=0
    if [[ ! -f "runs/adpo-$A/v0/checkpoint-final/adapter_model.safetensors" ]]; then
      if wait_for_gpu "${TRAIN_GPU_GIB:-24}"; then
        PYTHONNOUSERSITE=1 .venv-swift/bin/python tools/adpo_train.py --data "$DATA" --arm "$A" || rc=1
      else rc=1; fi
    fi
    if (( rc == 0 )) && [[ ! -f "$MODEL/.complete" ]]; then
      PYTHONNOUSERSITE=1 .venv-swift/bin/python tools/weights/merge_adapter.py "runs/adpo-$A/v0/checkpoint-final" "$MODEL" || rc=1
    fi
    if (( rc == 0 )) && wait_for_gpu 16; then EVAL_GPU_UTIL=$(eval_gpu_util) tools/eval_suite.sh "$DATA" "$MODEL"; rc=$?
    else rc=1; fi
    (( rc == 0 )) && (( $(summaries "adpo-$A-ckpt1-merged") >= 4 )) && rm -rf "$MODEL"   # the adapter stays
  elif [[ "$KIND" == contrast ]]; then
    tag="contrast $A"
    [[ -f "results/prior_contrast/Qwen3.5-4B/prior_contrast.json" ]] && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    if wait_for_gpu 16; then uv run tools/prior_contrast.py --data "$DATA"; rc=$?; else rc=1; fi
  elif [[ "$KIND" == train ]]; then
    ARM=$A FMT=$B SEED=$C RUN="${A}-${B}-qwen3.5-s${C}" tag="train $A/$B/s$C"
    LAYERS=""; [[ "${D:-}" == late ]] && { LAYERS=16-31; RUN="$RUN-L16-31"; tag="$tag (LoRA layers 16-31)"; }
    [[ -f "$DATA/exports/$ARM/qwen3.5/$FMT/train.jsonl" ]] || { STATUS+=("$tag: skipped (no export)"); continue; }
    m=$(merged_of "$RUN")
    if [[ -n "$m" ]] && (( $(summaries "$RUN-$(basename "$m" | sed 's/checkpoint-/ckpt/')") >= 4 )); then
      STATUS+=("$tag: already done"); continue
    fi
    step "$tag"
    if wait_for_gpu "${TRAIN_GPU_GIB:-24}"; then LORA_LAYERS=$LAYERS tools/train_arm.sh "$DATA" "$ARM" "$FMT" "$SEED"; rc=$?
    else rc=1; fi
  else
    STYLE=$B tag="eval $A +$B"
    case $STYLE in point) T=+point;; point-total) T=+pointT;; direct) T=+direct;; defam) T=+defam;; point-defam) T=+pointTdefam;;
      *) STATUS+=("$tag: unknown style"); continue;; esac
    if [[ "$A" == base ]]; then MODEL=$BASE NAME="Qwen3.5-4B$T"
    else
      MODEL=$(merged_of "$A")
      [[ -n "$MODEL" ]] || { STATUS+=("$tag: skipped ($A not trained yet)"); continue; }
      NAME="$A-$(basename "$MODEL" | sed 's/checkpoint-/ckpt/')$T"
    fi
    (( $(summaries "$NAME") >= 4 )) && { STATUS+=("$tag: already done"); continue; }
    step "$tag"
    if wait_for_gpu 16; then PROMPT_STYLE=$STYLE EVAL_GPU_UTIL=$(eval_gpu_util) tools/eval_suite.sh "$DATA" "$MODEL"; rc=$?
    else rc=1; fi
  fi
  mins=$(( ($(date +%s) - t0) / 60 ))
  if (( rc == 0 )); then STATUS+=("$tag: done in $mins min")
  else STATUS+=("$tag: FAILED after $mins min (see log; rerun the queue to retry)"); fi
  # Re-score every saved answer with the current parser (picks up parser fixes after a git pull), then
  # rebuild RESULTS.md. No GPU, ~1 min.
  uv run tools/rescore_results.py results >/dev/null 2>&1 || true
  status
done

step "queue finished"
printf '  %s\n' "${STATUS[@]}"
uv run tools/rescore_results.py results >/dev/null 2>&1 || true
cat results/RESULTS.md
uv run python tools/results_report.py --data "$DATA" || echo "WARNING: results report failed (results are still in results/)"
uv run tools/tricks_report.py results reports/tricks || echo "WARNING: tricks report failed"
echo
echo "summary: results/RESULTS.md   report: results/report.tar.gz   log: $LOG"
echo "download: tar czf queue_results.tgz results runs/*/v*/logging.jsonl runs/*/v*/args.json $LOG"
