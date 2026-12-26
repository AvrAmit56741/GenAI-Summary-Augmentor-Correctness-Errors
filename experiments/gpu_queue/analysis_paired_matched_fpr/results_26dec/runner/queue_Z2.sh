#!/usr/bin/env bash
# CPU only (user, 26 Dec ~09:10): exp 3 matched false-alarm scoring of B1 seeds 13 and 7 and B2 seed 42, then the paired
# matched-false-alarm bootstrap (runner/paired_matched_bootstrap.py) for every multi-seed arm. Results in analysis_26dec/.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" Z2
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
V="$ROOT/repo_M/experiments/verifier_retrain_sparse_errors/finetune/outputs"; AN="$ROOT/analysis_26dec"; mkdir -p "$AN"
B="$ROOT/runner/paired_matched_bootstrap.py"; E9="$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"
R="$ROOT/repo_M"; for t in B1_seed13 B1_seed7 B2_seed42; do step exp3_${t}_matched_fpr matched "$V/verifier_$t" $t; done
step boot_exp9 "$PYTHON" "$B" exp9 "$E9" "$E9/results" "$AN/paired_matched_exp9.txt" INJ RPI RP
step boot_repoA "$PYTHON" "$B" matched "$ROOT/repo_A/paper/results/eval" "$AN/paired_matched_exp4_exp6_exp7_exp8.txt" PWF=PWF_seed42,PWF_seed13,PWF_seed7 CI=CI_seed42,CI_seed13,CI_seed7 CJ=CJ_seed42,CJ_seed13,CJ_seed7 CPWF=CPWF_seed42
step boot_repoM "$PYTHON" "$B" matched "$ROOT/repo_M/paper/results/eval" "$AN/paired_matched_exp3_exp5_exp1.txt" B1=B1_seed42,B1_seed13,B1_seed7 B2=B2_seed42 TK=TK_seed42 TKPW=TKPW_seed42 R0=R0_seed13 R2=R2_seed42,R2_seed13,R2_seed7
echo "[$(date '+%F %T')] QUEUE Z2 DONE" | tee -a "$STEPLOG"
