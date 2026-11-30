#!/usr/bin/env bash
set -uo pipefail
DATA=/mnt/data/skripsi-ryan-adidaru
LOG=$DATA/skip50.log
: > "$LOG"
ADAPTER=$DATA/runs/adapter_online300/adapter_model.safetensors
# Wait until training has written a stable adapter and no trainer is running.
while true; do
  if [ -f "$ADAPTER" ] && ! pgrep -f "train_b0_eggrpo.py.*adapter_online300" >/dev/null; then
    s1=$(stat -c %s "$ADAPTER" 2>/dev/null || echo 0); sleep 3
    s2=$(stat -c %s "$ADAPTER" 2>/dev/null || echo 0)
    [ "$s1" = "$s2" ] && [ "$s1" -gt 100000000 ] && break
  fi
  sleep 5
done
echo "adapter stable; stopping old data300 parent" | tee -a "$LOG"
pkill -f "run_data300_queue.sh" 2>/dev/null || true
pkill -f "eval_uavflow_test_5090.py.*ablation_eval" 2>/dev/null || true
pkill -f "serve_openvla_actions.py.*8010" 2>/dev/null || true
pkill -9 -x Collection 2>/dev/null || true
sleep 2
grep -q '^DATA300_DONE$' "$DATA/data300_queue.log" 2>/dev/null || echo DATA300_DONE >> "$DATA/data300_queue.log"
echo SKIP50_DONE | tee -a "$LOG"
