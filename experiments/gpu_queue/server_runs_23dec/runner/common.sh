# sourced by the queue scripts: common environment and the step() logger
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; NAME="$1"
export PYTHON="$HOME/.conda/envs/mfact/bin/python" PATH="$HOME/.conda/envs/mfact/bin:$PATH"
export RELEASED="$HOME/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric"
export WANDB_PROJECT="${WANDB_PROJECT:-verifier_gpu_queue}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
STEPLOG="$ROOT/logs/$NAME.steps.log"; mkdir -p "$ROOT/logs"
step() {  # step <label> <command...> : logs start/end/rc/duration; a failed step does not stop the queue
  local label="$1"; shift; local t0=$SECONDS
  echo "[$(date '+%F %T')] START $label :: $*" | tee -a "$STEPLOG"
  "$@"; local rc=$?
  echo "[$(date '+%F %T')] END   $label rc=$rc ($(( (SECONDS-t0)/60 )) min)" | tee -a "$STEPLOG"
  nvidia-smi --query-gpu=name,memory.used --format=csv,noheader >> "$STEPLOG" 2>/dev/null
  return 0
}
matched() {  # matched <model dir> <name> : real errors at a matched false-alarm rate (rule 1 of every README)
  ( cd "$R/paper/results/eval" && "$PYTHON" exp_real_errors_matched_fpr.py "$1" "$2" "retrain_bench_$2.jsonl" )
}
echo "[$(date '+%F %T')] queue $NAME on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, job ${SLURM_JOB_ID:-?}" | tee -a "$STEPLOG"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee -a "$STEPLOG"
trim_work() {  # trim_work <outputs dir> : drop the duplicate model copies in work_* once a run has copied its model to verifier_*; logs stay
  local o="$1"; for w in "$o"/work_*; do [ -d "$w" ] || continue
    local v="$o/verifier_${w##*/work_}"; [ -f "$v/all_results.json" ] && rm -rf "$w/model" "$w/model_best" && echo "trimmed $w"; done; return 0; }
trim_ckpt() {  # trim_ckpt <model dir> : drop optimizer state and duplicate weights in HF checkpoints after training
  [ -f "$1/all_results.json" ] && rm -f "$1"/checkpoint-*/{optimizer.pt,model.safetensors,scheduler.pt,rng_state.pth} && echo "trimmed checkpoints of $1"; return 0; }
