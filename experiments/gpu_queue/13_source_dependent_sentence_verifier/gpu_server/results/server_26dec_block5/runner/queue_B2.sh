#!/usr/bin/env bash
# GPU B2 (RTX 4090, job 25901192): exp 13 block 5 shared list, after queue E6
exec "$(dirname "$(readlink -f "$0")")/exp13_block5_tasks.sh" B2 "$HOME/gpu_queue_runs/logs/E6.steps.log" "QUEUE E6 DONE"
