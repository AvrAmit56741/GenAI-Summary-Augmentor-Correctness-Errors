#!/usr/bin/env bash
# GPU W3 (RTX 6000 Ada 48 GB, the user's job 25900391, idle; user approved 25 Dec 23:56): backlog list, starts at once
exec "$(dirname "$(readlink -f "$0")")/backlog_tasks.sh" W3 "$HOME/gpu_queue_runs/runner/common.sh" "step()"
