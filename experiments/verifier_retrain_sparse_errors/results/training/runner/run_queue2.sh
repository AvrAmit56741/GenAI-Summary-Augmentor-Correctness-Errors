#!/usr/bin/env bash
# run_queue2.sh: like run_queue.sh, but if a run has a checkpoint and no all_results.json it resumes from the newest checkpoint (after preemption).
# Same as experiments/.../finetune/run_finetune.sh (same script, hyperparameters.args and arguments), except:
#  - answers "y" to the trust_remote_code prompt of dicta-il/neodictabert (run_finetune.sh feeds /dev/null)
#  - skips runs whose output already has all_results.json (resume after a crash)
# EXTRA_ARGS: optional extra arguments (smoke tests only).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; R="$(dirname "$HERE")"
E="$R/experiments/verifier_retrain_sparse_errors/finetune"
DATA_ROOT="${DATA_ROOT:-$R/thesisdatasets/finetune_datasets}"
OUT_ROOT="${OUT_ROOT:-$R/outputs}"
PY="${PY:-$HOME/.conda/envs/mfact/bin/python}"
TEST_FILE="$DATA_ROOT/1_binary_verifier_RELEASED_041225/test.csv"
log(){ echo "$(date "+%F %T") [$(hostname -s)] $*" | tee -a "$OUT_ROOT/queue.log"; }
for item in "$@"; do
  run="${item%%:*}"; seed="${item##*:}"
  train="$(awk -F"\t" -v r="$run" "\$1==r{print \$2}" "$E/runs.tsv")"
  val="$(awk -F"\t" -v r="$run" "\$1==r{print \$3}" "$E/runs.tsv")"
  out="$OUT_ROOT/verifier_${run}_seed${seed}"
  if [ -f "$out/all_results.json" ]; then log "skip $run seed $seed (already done)"; continue; fi
  for f in "$DATA_ROOT/$train" "$DATA_ROOT/$val" "$TEST_FILE"; do [ -f "$f" ] || { log "missing $f"; exit 1; }; done
  mkdir -p "$out"; RESUME=""; ck=$(ls -d "$out"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -n 1)
  if [ -n "$ck" ]; then RESUME="--resume_from_checkpoint $ck"; [ -f "$out/train.log" ] && mv "$out/train.log" "$out/train_before_$(date +%H%M%S).log"; fi
  log "START $run seed $seed -> $out ${RESUME}"
  yes y | "$PY" "$E/finetune_binary_verifier.py" $(tr "\n" " " < "$E/hyperparameters.args") \
    --train_file "$DATA_ROOT/$train" --validation_file "$DATA_ROOT/$val" --test_file "$TEST_FILE" \
    --seed "$seed" --output_dir "$out" ${EXTRA_ARGS:-} $RESUME > "$out/train.log" 2>&1
  rc=${PIPESTATUS[1]}
  if [ "$rc" -eq 0 ] && [ -f "$out/all_results.json" ]; then log "DONE $run seed $seed"; else log "FAILED $run seed $seed (exit $rc), see $out/train.log"; fi
done
log "queue finished: $*"
