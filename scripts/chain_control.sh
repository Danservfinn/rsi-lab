#!/usr/bin/env bash
# Start the control arm once the main arm's launcher (pid $1) exits and the main ledger has run_end.
cd "$(dirname "$0")/.." || exit 1
while kill -0 "$1" 2>/dev/null; do sleep 300; done
if grep -qh '"type": "run_end"' runs/main/ledger/*.jsonl; then
  exec scripts/run_arm.sh configs/control.yaml runs/control
fi
echo "$(date '+%F %T') main arm ended without run_end; control not started" >> runs/control/run.log
