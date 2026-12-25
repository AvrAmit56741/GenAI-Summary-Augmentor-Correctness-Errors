#!/usr/bin/env bash
# GPU M6 (RTX 4090 <node>, job 25901192): exp 13 runs of 26 Dec after exp 12 queue L2 (incl. its evaluation)
exec "$(dirname "$(readlink -f "$0")")/exp13_26dec_tasks.sh" M6 "$HOME/gpu_queue_runs/logs/L2.steps.log" "QUEUE L2 DONE"
