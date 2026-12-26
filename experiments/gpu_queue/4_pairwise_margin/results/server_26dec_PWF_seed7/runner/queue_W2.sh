#!/usr/bin/env bash
# GPU W2 (RTX 4090, job 25942656): backlog list (exp 4, 7, 9 extra seeds) after exp 3 queue Y2
exec "$(dirname "$(readlink -f "$0")")/backlog_tasks.sh" W2 "$HOME/gpu_queue_runs/logs/Y2.steps.log" "QUEUE Y2 DONE"
