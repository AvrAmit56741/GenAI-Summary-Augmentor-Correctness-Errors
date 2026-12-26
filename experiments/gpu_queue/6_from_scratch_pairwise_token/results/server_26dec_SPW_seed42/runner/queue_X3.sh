#!/usr/bin/env bash
# GPU X3 (RTX 6000 Ada, job 25972643, 18h, submitted 26 Dec on user request): exp5 seeds + exp6
exec "$(dirname "$(readlink -f "$0")")/exp56_tasks.sh" X3 25972643
