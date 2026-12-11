#!/usr/bin/env bash
# Run one arm with the Mac kept awake, resuming automatically after a crash.
#
#   scripts/run_arm.sh configs/v0.yaml runs/main [extra rsi-lab run flags, e.g. --dev]
#
# - caffeinate -ims holds an idle/disk/system-sleep assertion for exactly as long as this script runs
#   (system sleep is only preventable on AC power; closing the lid without an external display still sleeps).
# - Every attempt passes --resume: a fresh run dir starts at round 0, an existing one continues from its last
#   completed round (state rebuilt from the ledger).
# - Exit code 2 is a refusal (unsealed protocol, mismatch): never retried. Other failures (out of memory,
#   Metal errors) are retried up to MAX_RESUMES times, 60 s apart.
# - Output is appended to <run-dir>/run.log.
set -u
if [ $# -lt 2 ]; then
  echo "usage: $0 CONFIG RUN_DIR [rsi-lab run flags...]" >&2
  exit 64
fi
config=$1
run_dir=$2
shift 2
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$run_dir"
log="$run_dir/run.log"
max_resumes=${MAX_RESUMES:-5}

caffeinate -ims -w $$ &

attempt=0
while :; do
  echo "=== $(date '+%F %T') attempt $((attempt + 1)): rsi-lab run --config $config --run-dir $run_dir --resume $*" >>"$log"
  uv run rsi-lab run --config "$config" --run-dir "$run_dir" --resume "$@" >>"$log" 2>&1
  code=$?
  echo "=== $(date '+%F %T') exit $code" >>"$log"
  if [ "$code" -eq 0 ] || [ "$code" -eq 2 ]; then
    exit "$code"
  fi
  attempt=$((attempt + 1))
  if [ "$attempt" -gt "$max_resumes" ]; then
    echo "=== giving up after $max_resumes resumes" >>"$log"
    exit "$code"
  fi
  sleep 60
done
