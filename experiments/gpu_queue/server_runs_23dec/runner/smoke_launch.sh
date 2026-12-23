#!/usr/bin/env bash
# smoke_launch.sh <jobid> <A|B|C> : runs smoke_<X>.sh inside the job, detached; output logs/smoke_<X>.log
ROOT="$HOME/gpu_queue_runs"; mkdir -p "$ROOT/logs"
setsid nohup srun --overlap --jobid="$1" --ntasks=1 bash "$ROOT/runner/smoke_$2.sh" > "$ROOT/logs/smoke_$2.log" 2>&1 < /dev/null &
echo "smoke $2 on job $1 (pid $!)"
