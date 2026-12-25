#!/usr/bin/env bash
# launch.sh <jobid> <name> <queue script> : runs the queue in a tmux session on the job's node, detached from SSH/VPN.
# setsid nohup srun --overlap starts a job step that owns a tmux server; the step lives while the session lives, so
# closing SSH, losing the VPN or logging out does not stop it. Only the SLURM job's end (time limit, scancel,
# preemption) does. Pane output: logs/<name>.tmux.log, step log: logs/<name>.steps.log
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; J="$1"; N="$2"; Q="$(readlink -f "$3")"
SOCK="/tmp/gq-$USER-$J-$N"; L="$ROOT/logs"; mkdir -p "$L"
cat > "$L/step_$N.sh" <<EOS
#!/usr/bin/env bash
tmux -S $SOCK new-session -d -s $N -x 220 -y 50 "bash $Q; echo QUEUE_EXITED; sleep 600"
tmux -S $SOCK pipe-pane -o -t $N "cat >> $L/$N.tmux.log"
echo "tmux $N started on \$(hostname) job $J socket $SOCK at \$(date)"
while tmux -S $SOCK has-session -t $N 2>/dev/null; do sleep 60; done
echo "tmux $N ended \$(date)"
EOS
chmod +x "$L/step_$N.sh"
setsid nohup srun --overlap --jobid="$J" --ntasks=1 "$L/step_$N.sh" > "$L/$N.launcher.log" 2>&1 < /dev/null &
echo "launched $N on job $J (pid $!)"
echo "attach: srun --overlap --jobid=$J --pty tmux -S $SOCK attach -t $N   (detach: Ctrl-b d)"
