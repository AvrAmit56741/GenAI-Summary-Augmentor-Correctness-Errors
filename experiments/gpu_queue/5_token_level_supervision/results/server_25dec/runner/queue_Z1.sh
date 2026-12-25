#!/usr/bin/env bash
# CPU only, inside RTX 4090 job 25901193 (its GPU trains exp 3 B1 seed 13): rule 1 of the exp 5 and exp 3 READMEs, real
# erroneous summaries at a matched false-alarm rate, for TK, TKPW (exp 5) and B1 seed 42 (exp 3 stage 1).
set -u; Q=Z1; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6; R="$ROOT/repo_M"
step exp5_TK_matched_fpr   matched "$R/experiments/gpu_queue/5_token_level_supervision/outputs/verifier_TK_seed42" TK_seed42
step exp5_TKPW_matched_fpr matched "$R/experiments/gpu_queue/5_token_level_supervision/outputs/verifier_TKPW_seed42" TKPW_seed42
step exp3_B1_42_matched_fpr matched "$R/experiments/verifier_retrain_sparse_errors/finetune/outputs/verifier_B1_seed42" B1_seed42
echo "[$(date '+%F %T')] QUEUE $Q DONE" | tee -a "$STEPLOG"
