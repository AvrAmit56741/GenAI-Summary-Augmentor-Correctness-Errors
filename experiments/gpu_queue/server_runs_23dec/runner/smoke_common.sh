set -u; ROOT="$HOME/gpu_queue_runs"; R="$ROOT/repo_smoke"; G="$R/experiments/gpu_queue"; EV="$R/paper/results/eval"
export PYTHON="$HOME/.conda/envs/mfact/bin/python" WANDB_MODE=disabled PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export RELEASED="$HOME/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric"
s() { echo; echo "##### [$(date '+%T')] $1"; shift; "$@"; echo "##### rc=$? [$(date '+%T')]"; }
echo "smoke on $(hostname) job ${SLURM_JOB_ID:-?} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
# small held-out file: the 10 longest rows (worst case for memory)
[ -f "$ROOT/smoke_held.csv" ] || "$PYTHON" -c "
import pandas as pd; d=pd.read_csv('$R/thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/eval_balanced_heldout.csv')
d.assign(_l=d.premise.str.len()).sort_values('_l').tail(10).drop(columns='_l').to_csv('$ROOT/smoke_held.csv', index=False)"
