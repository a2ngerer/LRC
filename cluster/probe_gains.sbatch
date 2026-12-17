#!/usr/bin/env bash
# Fresh-network layerwise gain probe (#165): one array task = one line of
# PG_JOBS (";"-separated), each line "task variant seeds [grad]" for
# experiments/probe_layer_gains.py. Submitted by cluster/submit_probe_gains.sh.
#
#SBATCH --job-name=probe-gains
#SBATCH --partition=GPU-a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
set -euo pipefail
RUN_DIR="${RUN_DIR:?RUN_DIR not set: submit via cluster/submit_probe_gains.sh}"
IFS=";" read -r -a jobs <<<"${PG_JOBS:?PG_JOBS not set}"
line="${jobs[${SLURM_ARRAY_TASK_ID:?}]}"
read -r task variant seeds grad <<<"$line"
out="$RUN_DIR/results/${task}_${variant}_${seeds}.csv"
mkdir -p "$RUN_DIR/results"
if [[ -f "$out" ]]; then echo "done: $out"; exit 0; fi

source cluster/_common.sh
cc_setup_tmpdir
cc_setup_cuda_ld
cc_setup_tf_env 1

cmd=(uv run python experiments/probe_layer_gains.py --task "$task"
     --variant "$variant" --seeds "$seeds" --out "$out")
[[ "${grad:-}" == grad ]] && cmd+=(--grad)
echo "+ ${cmd[*]}"
"${cmd[@]}"
