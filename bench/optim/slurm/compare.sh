#!/bin/bash
#SBATCH --job-name=lbfgsb-compare
#SBATCH --output=bench/optim/logs/%x-%j.out
#SBATCH --error=bench/optim/logs/%x-%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
# Args: <label> <variant>...; a variant is `new` (this tree) or a source tree in logs/src-<variant>/src.
# GPU runs are serial, since they share the card; CPU runs each get a core of their own.
set -euo pipefail
hostname; date
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
label="$1"; shift
out="bench/optim/logs/compare-$label"
source .venv/bin/activate
which python; python --version

run() {
  local src="$PWD/src"
  [ "$1" = new ] || src="$PWD/bench/optim/logs/src-$1/src"
  PYTHONPATH="$src" "${@:3}" python bench/optim/compare.py run --variant "$1" --dtype "$2" --out "$out" ${PROBLEMS:+--problems "$PROBLEMS"} \
    || echo "FAILED $1 $2"
}

if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null; then
  for variant in "$@"; do for dtype in ${DTYPES:-f64 f32}; do run "$variant" "$dtype"; done; done
else
  export JAX_PLATFORMS=cpu
  mapfile -t cores < <(python -c "import os; print(*sorted(os.sched_getaffinity(0)), sep='\n')")
  i=0
  for variant in "$@"; do for dtype in ${DTYPES:-f64 f32}; do
    run "$variant" "$dtype" taskset -c "${cores[$((i++ % ${#cores[@]}))]}" &
    ((i % ${#cores[@]})) || wait
  done; done
  wait
fi
python bench/optim/compare.py table --out "$out" | tee "$out/table.txt"
date
