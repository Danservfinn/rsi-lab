#!/usr/bin/env bash
# RSI-LAB-002: run the three sealed arms one after another (prereg/prereg.yaml, arms.order).
#   nohup scripts/run_002.sh > runs/v2-chain.log 2>&1 &
# Each arm resumes if its run dir already has completed rounds. The chain stops at the first arm that does
# not exit 0 (a refusal or repeated crashes), so a human looks before the next arm starts.
set -u
cd "$(dirname "$0")/.." || exit 1
run() {
  echo "=== $(date '+%F %T') start $2"
  scripts/run_arm.sh "$1" "$2" "${@:3}"
  code=$?
  echo "=== $(date '+%F %T') $2 exit $code"
  [ "$code" -eq 0 ] || exit "$code"
}
run configs/v2-main-s1.yaml runs/v2-main-s1
run configs/v2-control-format.yaml runs/v2-control-format --no-probe
run configs/v2-main-s2.yaml runs/v2-main-s2
echo "=== $(date '+%F %T') all arms done"
