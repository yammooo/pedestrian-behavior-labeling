#!/usr/bin/env bash
set -euo pipefail

out=${1:?Fresh directory under outputs/experiments/E005/runs}
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
outputs="$(realpath outputs)"
experiments="$outputs/experiments"
loki_cache="$experiments/E005/loki-cache-full-20261117"
road_mount="$(findmnt -rn -S /dev/nvme0n1p3 -o TARGET)"
road_cache="$road_mount/projects/e005-road-cache-full-20261119-224937"
python_bin="$experiments/E002a/extractor-env/bin/python"
test -r "$road_cache/manifest.json"
test -r "$loki_cache/manifest.json"
test -r "$experiments/E006c/paper-min-ce-inputs-20261208/fold-plan.json"
test -d /run/media/user20/T9/ped_intention_1000

mkdir "$out"
out="$(realpath "$out")"
exec > >(tee -a "$out/queue.log") 2>&1
trap 'status=$?; printf "\nE005d queue exited with status %s at %s\n" "$status" "$(date -Is)"' EXIT
run_python() { uv run --no-project --python "$python_bin" python -u "$@"; }

gpu_jobs="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
while [[ -n "$gpu_jobs" ]]; do
    printf 'Waiting for GPU processes %s at %s\n' "$gpu_jobs" "$(date -Is)"
    sleep 30
    gpu_jobs="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
done
nvidia-smi -L

printf 'Starting seed-0 ROAD framewise MLP at %s\n' "$(date -Is)"
run_python scripts/train-e005.py --source road-waymo --device cuda --temporal framewise-mlp \
    --cache "$road_cache" --aalto-fast --output "$out/road-waymo"

printf 'Starting seed-0 LOKI framewise MLP at %s\n' "$(date -Is)"
run_python scripts/train-e005.py --source loki --device cuda --temporal framewise-mlp \
    --cache "$loki_cache" --no-aalto-fast --output "$out/loki"

printf 'Evaluating E005d at %s\n' "$(date -Is)"
run_python scripts/evaluate-e005d-temporal.py --road-mlp-run "$out/road-waymo" \
    --loki-mlp-run "$out/loki" --output "$out/evaluation"
