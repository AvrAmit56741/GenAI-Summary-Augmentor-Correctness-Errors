#!/usr/bin/env bash
# wait_launch.sh <jobid> <name> <queue script>: waits on the login node until the job runs, then starts the queue with launch.sh
J="$1"; N="$2"; Q="$3"; D="$(cd "$(dirname "$0")" && pwd)"
while :; do s=$(squeue -j "$J" -h -o %T 2>/dev/null); [ "$s" = RUNNING ] && break; [ -z "$s" ] && { echo "job $J gone $(date)"; exit 1; }; sleep 60; done
sleep 30; echo "job $J running $(date)"; "$D/launch.sh" "$J" "$N" "$Q"
