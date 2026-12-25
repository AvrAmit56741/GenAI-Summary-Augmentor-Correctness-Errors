#!/usr/bin/env bash
# GPU B1 (RTX 4090, job 25901191): exp 13 block 5 shared list, after queue F5
exec "$(dirname "$(readlink -f "$0")")/exp13_block5_tasks.sh" B1 "$HOME/gpu_queue_runs/logs/F5.steps.log" "QUEUE F5 DONE"
