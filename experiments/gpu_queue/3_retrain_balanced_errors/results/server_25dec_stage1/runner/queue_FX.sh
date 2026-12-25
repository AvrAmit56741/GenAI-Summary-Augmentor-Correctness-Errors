#!/usr/bin/env bash
# exp 3 stage 1 on job 25901193 if this RTX 4090 is the first to finish its exp10/exp5 queue EX
exec "$(dirname "$(readlink -f "$0")")/exp3_after.sh" FX "$HOME/gpu_queue_runs/logs/EX.steps.log" "QUEUE EX DONE"
