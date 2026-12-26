#!/usr/bin/env bash
# GPU X2 (RTX 4090, job 25942656, ~8.7h left): exp5 seeds + exp6 (user approved 26 Dec)
exec "$(dirname "$(readlink -f "$0")")/exp56_tasks.sh" X2 25942656
