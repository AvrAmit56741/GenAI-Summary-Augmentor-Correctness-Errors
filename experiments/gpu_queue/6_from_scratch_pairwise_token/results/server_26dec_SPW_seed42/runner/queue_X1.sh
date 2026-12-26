#!/usr/bin/env bash
# GPU X1 (RTX 6000 Ada, user job 25900391): exp5 seeds + exp6 (user approved 26 Dec)
exec "$(dirname "$(readlink -f "$0")")/exp56_tasks.sh" X1 25900391
