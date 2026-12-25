#!/usr/bin/env bash
# exp 3 stage 1 on job 25901192 if this RTX 4090 is the first to finish its exp10/exp5 queue E6
exec "$(dirname "$(readlink -f "$0")")/exp3_after.sh" F6 "$HOME/gpu_queue_runs/logs/E6.steps.log" "QUEUE E6 DONE"
