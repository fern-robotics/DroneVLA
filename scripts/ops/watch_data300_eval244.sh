#!/bin/bash
DATA=/mnt/data/skripsi-ryan-adidaru
while ! grep -q DATA300_DONE "$DATA/data300_queue.log" 2>/dev/null; do
  if grep -q DATA300_FAIL "$DATA/data300_queue.log" 2>/dev/null; then
    echo "data300 failed; 244 eval not started" >> "$DATA/data300_eval244.log"; exit 1
  fi
  sleep 60
done
bash /home/digilab/ws/skripsi-ryan-adidaru/run_data300_eval244.sh >> "$DATA/data300_eval244.log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  bash /home/digilab/ws/skripsi-ryan-adidaru/run_schedules_queue.sh >> "$DATA/schedules_launch.log" 2>&1
fi
exit $rc
