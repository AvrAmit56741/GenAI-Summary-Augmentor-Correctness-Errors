#!/usr/bin/env bash
# GPU B3 (RTX 4090, job 25901193): exp 13 block 5 shared list, after queue V5
exec "$(dirname "$(readlink -f "$0")")/exp13_block5_tasks.sh" B3 "$HOME/gpu_queue_runs/logs/V5.steps.log" "QUEUE V5 DONE"
