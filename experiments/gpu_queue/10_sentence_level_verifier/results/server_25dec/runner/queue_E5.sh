#!/usr/bin/env bash
# GPU E5 (RTX 4090 <node>, job 25901191): shared exp10/exp5 list after exp 13 queue M5
exec "$(dirname "$(readlink -f "$0")")/exp10_5_tasks.sh" E5 "$HOME/gpu_queue_runs/logs/M5.steps.log" "QUEUE M5 DONE"
