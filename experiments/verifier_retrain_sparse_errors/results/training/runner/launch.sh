#!/usr/bin/env bash
# launch.sh <jobid> <runs...>   e.g.  EXTRA_ARGS="..." launch.sh 25801849 R2:42 R0:13
# Writes outputs/job_<jobid>.sh with the exact command, then runs it in a tmux session on the job node,
# fully detached from SSH (setsid nohup). Pane output: outputs/tmux_<jobid>.log
set -u
R="$(cd "$(dirname "$0")/.." && pwd)"; J="$1"; shift
SOCK="/tmp/vr-$USER-$J"; O="$R/outputs"; mkdir -p "$O"
{ echo "#!/usr/bin/env bash"
  echo "cd $(printf %q "$R")"
  echo "export EXTRA_ARGS=$(printf %q "${EXTRA_ARGS:-}")"
  echo "exec $(printf %q "$R/runner/${QUEUE:-run_queue.sh}") $(printf "%q " "$@")"; } > "$O/job_$J.sh"
chmod +x "$O/job_$J.sh"
cat > "$O/step_$J.sh" <<EOF
#!/usr/bin/env bash
tmux -S $SOCK new-session -d -s train -x 200 -y 50 "$O/job_$J.sh"
tmux -S $SOCK pipe-pane -o -t train "cat >> $O/tmux_$J.log"
echo "tmux started on \$(hostname) socket $SOCK at \$(date)"
while tmux -S $SOCK has-session -t train 2>/dev/null; do sleep 60; done
echo "tmux session ended \$(date)"
EOF
chmod +x "$O/step_$J.sh"
setsid nohup srun --overlap --jobid="$J" --ntasks=1 "$O/step_$J.sh" > "$O/launcher_$J.log" 2>&1 < /dev/null &
echo "launched (pid $!); queue: $*"
echo "attach: srun --overlap --jobid=$J --pty tmux -S $SOCK attach -t train   (detach: Ctrl-b d)"
