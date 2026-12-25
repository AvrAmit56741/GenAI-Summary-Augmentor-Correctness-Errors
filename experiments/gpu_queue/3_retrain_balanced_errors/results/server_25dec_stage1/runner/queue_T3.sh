#!/usr/bin/env bash
# GPU T3 (lab RTX 2080 Ti 11 GB <node>, job 25914131): memory/speed test of exp 3 stage 1 (B1 seed 42) before a full run:
# 30 optimizer steps (480 samples) at the full max length 4096, output to a throwaway folder.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" T3
export PYTHON="$HOME/.conda/envs/mfact/bin/python" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(while sleep 10; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/T3.gpu.txt"; done) & MON=$!
F="$ROOT/repo_M/experiments/verifier_retrain_sparse_errors/finetune"; cd "$F"
step exp3_memtest env OUT_ROOT="$ROOT/exp3_smoke" RUNS="$F/runs_v2.tsv" HP="$F/hyperparameters_v2.args" EXTRA_ARGS="--max_train_samples 480 --max_steps 30 --eval_steps 1000 --save_steps 1000 --do_eval False --do_predict False --load_best_model_at_end False --gradient_checkpointing True" ./run_finetune.sh B1 42
kill $MON; echo "[$(date '+%F %T')] QUEUE T3 DONE" | tee -a "$STEPLOG"
