#!/usr/bin/env bash
# GPU W1 (RTX 4090, job 25901193): backlog list (exp 4, 7, 9 extra seeds) after exp 3 queue Y1
exec "$(dirname "$(readlink -f "$0")")/backlog_tasks.sh" W1 "$HOME/gpu_queue_runs/logs/Y1.steps.log" "QUEUE Y1 DONE"
