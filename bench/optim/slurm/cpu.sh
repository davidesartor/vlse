#!/bin/bash
# One solver:dtype:sweep:exponent point per array task, picked from the args by task id. jax shards the
# batch across the allocated cores, one serial `lax.map` each; scipy's Fortran is serial whatever
# the width, so it only appears in the single-core job's configs. Args: <config>...
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export UV_PROJECT_ENVIRONMENT="${SLURM_TMPDIR:-/tmp}/vlse-venv-$SLURM_JOB_ID"
trap 'rm -rf "$UV_PROJECT_ENVIRONMENT"' EXIT
# pinned to the first allocated cpus: on a shared node these are the job's own cores, on an
# exclusive one the low ids, which are one socket's cores and so one socket's memory
cores="${SLURM_CPUS_PER_TASK:-1}"
cpus="$(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' \
  | while IFS=- read -r first last; do seq "$first" "${last:-$first}"; done \
  | sed -n "1,${cores}p" | paste -sd,)"
echo "node: $(hostname), cpus: $cpus"

configs=("$@")
config="${configs[$((SLURM_ARRAY_TASK_ID - 1))]}"
IFS=: read -r solver dtype sweep exponent <<<"$config"
echo "config: $config"

common="--dtype $dtype --sweep $sweep --exponent $exponent --repeats ${REPEATS:-12} --reps ${REPS:-5} \
  --dim ${DIM:-64} --batch ${BATCH:-1024} --max-seconds ${MAX_SECONDS:-10}"

if [ "$cores" = 1 ]; then
  label="cpu-1core"
  [ "$solver" = scipy ] && label="scipy"
  taskset -c "$cpus" uv run --group bench python -m bench optim run \
    --solver "$solver" --label "$label" --threads 1 $common
else
  taskset -c "$cpus" uv run --group bench python -m bench optim run \
    --solver jax --label "cpu-${cores}core" --threads 1 --shards "$cores" $common
fi
