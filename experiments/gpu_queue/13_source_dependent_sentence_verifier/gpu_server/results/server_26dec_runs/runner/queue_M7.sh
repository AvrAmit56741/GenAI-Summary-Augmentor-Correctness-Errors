#!/usr/bin/env bash
# GPU M7 (lab RTX 2080 Ti 11 GB <node>, job 25914131): third worker on the shared exp 13 26-Dec task list (only 3-sentence runs were left when it joined)
exec "$(dirname "$(readlink -f "$0")")/exp13_26dec_tasks.sh" M7 "$HOME/gpu_queue_runs/logs/keeper_lab2080_25914131.log" "keeper on"
