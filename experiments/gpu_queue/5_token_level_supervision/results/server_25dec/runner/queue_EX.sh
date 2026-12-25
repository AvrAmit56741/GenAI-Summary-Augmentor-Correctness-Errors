#!/usr/bin/env bash
# GPU EX (RTX 4090 <node>, job 25901193): when X2 finishes exp10 SRP fold 1, stop X2 (sequential; it would go on to SRPI fold 2
# alone) and its just-started SRPI fold 2 run, set that partial run aside, then join the shared exp10/exp5 list.
set -u; ROOT="$HOME/gpu_queue_runs"; L="$ROOT/logs"; O="$ROOT/repo_M/experiments/gpu_queue/10_sentence_level_verifier/outputs"
until grep -q "END   exp10_SRP_fold1" "$L/X2.steps.log"; do sleep 5; done
tmux -S /tmp/gq-$USER-25901193-X2 kill-server 2>/dev/null; sleep 3
pkill -u "$USER" -f "run.sh SRPI 2" ; pkill -u "$USER" -f "SRPI_fold2_seed42"; sleep 10
mkdir -p "$L/exp10_preempted/x2_stopped"; for p in "$O/work_SRPI_fold2_seed42" "$O/train_SRPI_fold2_seed42.log" "$O/verifier_SRPI_fold2_seed42"; do [ -e "$p" ] && mv "$p" "$L/exp10_preempted/x2_stopped/"; done
echo "[$(date '+%F %T')] X2 stopped after exp10 SRP fold 1 by queue EX (work moved to the shared exp10/exp5 list)" | tee -a "$L/X2.steps.log"
exec "$ROOT/runner/exp10_5_tasks.sh" EX "$L/X2.steps.log" "X2 stopped after"
