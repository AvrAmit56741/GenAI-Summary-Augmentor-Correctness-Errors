#!/usr/bin/env bash
# GPU X2 (RTX 4090 <node>, job 25901193): takes over queue X after the L40S job 25900382 was preempted on 25 Dec 13:1x
# (X had finished exp10 SINJ, SRPI fold 0, SRP fold 0; SRPI fold 1 was cut off and is rerun from scratch).
# 1) exp 12 out-of-fold evaluation (failed in L2 only because real_error_summaries.csv was missing in the exp12 worktree)
# 2) exp 10 SRPI/SRP folds 1-4 + evaluation   3) exp 5 rehearsal, TK and TKPW seed 42 + evaluation. Peak memory of exp 10 on the L40S: 15.5 GB.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" X2
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/X2.gpu.txt"; done) & MON=$!
E12="$ROOT/exp12_gc/experiments/gpu_queue/12_llm_verifier"; cd "$E12"
step exp12_evaluate env PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" ./run.sh evaluate
export PYTHON="$HOME/.conda/envs/mfact/bin/python" RELEASED="$HOME/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E10="$ROOT/repo_M/experiments/gpu_queue/10_sentence_level_verifier"; cd "$E10"
for f in 1 2 3 4; do step exp10_SRPI_fold$f ./run.sh SRPI $f; trim_work "$E10/outputs"; step exp10_SRP_fold$f ./run.sh SRP $f; trim_work "$E10/outputs"; done
step exp10_evaluate ./run.sh evaluate
E5="$ROOT/repo_M/experiments/gpu_queue/5_token_level_supervision"; cd "$E5"
step exp5_smoke env OUT_ROOT="$E5/outputs_smoke" PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 ./run.sh TK 42
if [ -f "$E5/outputs_smoke/verifier_TK_seed42/all_results.json" ]; then
  rm -rf "$E5/outputs_smoke"/verifier_* "$E5/outputs_smoke"/work_*/model*
  for a in TK TKPW; do step exp5_${a}_s42 ./run.sh $a 42; trim_work "$E5/outputs"; done
  step exp5_evaluate ./run.sh evaluate
else echo "[$(date '+%F %T')] exp5 rehearsal failed: no exp5 runs" | tee -a "$STEPLOG"; fi
kill $MON; echo "[$(date '+%F %T')] QUEUE X2 DONE" | tee -a "$STEPLOG"
