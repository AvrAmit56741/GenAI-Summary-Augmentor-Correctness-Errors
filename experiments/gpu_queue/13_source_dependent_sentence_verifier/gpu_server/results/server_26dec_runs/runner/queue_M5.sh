#!/usr/bin/env bash
# GPU M5 (RTX 4090 <node>, job 25901191): exp 13 runs of 26 Dec after exp 12 queue L1
exec "$(dirname "$(readlink -f "$0")")/exp13_26dec_tasks.sh" M5 "$HOME/gpu_queue_runs/logs/L1.steps.log" "QUEUE L1 DONE"
