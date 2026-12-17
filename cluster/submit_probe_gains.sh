#!/usr/bin/env bash
# Sync the code tree and submit the fresh-network gain probe (#165,
# cluster/probe_gains.sbatch) as ONE array job into its own run folder
# (default 00_canary, BENCH overrides). PG_JOBS: ";"-separated lines
# "task variant seeds [grad]"; default: the full package-iii plan.
#
#   ./cluster/submit_probe_gains.sh probe-gains
#   PG_JOBS='duffing single 0' ./cluster/submit_probe_gains.sh -n probe-canary
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
source cluster/_run.sh
run_parse_args "$@"
[[ -n "$LABEL" ]] || { echo "a label is required" >&2; exit 2; }

PG_JOBS="${PG_JOBS:-pa base 0-4 grad
pa base 5-9 grad
lv base 0-9 grad
duffing base 0-9 grad
pa single 0-9 grad
duffing single 0-9 grad
pa depth 0-9
lv depth 0-9
duffing depth 0-9
pa factorial 0-9
pa samemask 0-9
lv samemask 0-9
duffing samemask 0-9
pa calcheck 0-9
lv calcheck 0-9
duffing calcheck 0-9}"
PG_JOBS="$(tr '\n' ';' <<<"$PG_JOBS" | sed 's/;*$//')"
if [[ "$PG_JOBS" == *"'"* ]]; then echo "PG_JOBS must not contain a single quote" >&2; exit 2; fi
n=$(tr ';' '\n' <<<"$PG_JOBS" | grep -c .)
RUN_ENV="PG_JOBS (${n} array tasks), output results/<task>_<variant>_<seeds>.csv"
RUN_COMMAND="${BENCH:+BENCH=${BENCH} }./cluster/submit_probe_gains.sh ${LABEL}"
RUN_COUNT="${n} array tasks, eval-only"
echo "array tasks: ${n}"
SBATCH_EXTRA="--array=0-$((n - 1))%8"

run_prepare "${BENCH:-00_canary}"
run_rsync
run_require_dataset
run_sbatch cluster/probe_gains.sbatch "PG_JOBS='${PG_JOBS}' "
