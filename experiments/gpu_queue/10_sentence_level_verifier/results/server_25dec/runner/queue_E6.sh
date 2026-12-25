#!/usr/bin/env bash
# GPU E6 (RTX 4090 <node>, job 25901192): shared exp10/exp5 list after exp 13 queue M6
exec "$(dirname "$(readlink -f "$0")")/exp10_5_tasks.sh" E6 "$HOME/gpu_queue_runs/logs/M6.steps.log" "QUEUE M6 DONE"
