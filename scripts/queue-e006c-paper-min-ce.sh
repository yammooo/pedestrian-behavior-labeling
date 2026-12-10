#!/usr/bin/env bash
set -euo pipefail

active_pid=${1:?Active adversarial training PID}
domain_run=${2:?Full adversarial run directory}
out=${3:?New paper evaluation directory}
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
outputs="$(realpath outputs)"
experiments="$outputs/experiments"
e005="$experiments/E005"
inputs="$experiments/E006c/paper-min-ce-inputs-20261208"
python_bin="$experiments/E002a/extractor-env/bin/python"
original="$e005/runs/loki-g-rgb-utonia-s0-20261118-074440"

mkdir "$out"
exec > >(tee -a "$out/queue.log") 2>&1
trap 'status=$?; printf "\nQueue exited with status %s at %s\n" "$status" "$(date -Is)"' EXIT
(cd "$inputs" && sha256sum -c SHA256SUMS)

run_python() { uv run --no-project --python "$python_bin" python -u "$@"; }

printf 'Waiting for adversarial training PID %s at %s\n' "$active_pid" "$(date -Is)"
while [[ "$(ps -ww -p "$active_pid" -o args=)" == *train-e007-domain-adversarial.py*"$domain_run"* ]]; do
    sleep 30
done
test -r "$domain_run/best-ce.pt"
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do
    printf 'Waiting for idle GPU at %s\n' "$(date -Is)"
    sleep 30
done
printf 'GPU available at %s\n' "$(date -Is)"
road_mount="$(findmnt -rn -S /dev/nvme0n1p3 -o TARGET)"
road_cache="$road_mount/projects/e005-road-cache-full-20261119-224937"
test -r "$road_cache/manifest.json"
test -d /run/media/user20/T9/ped_intention_1000

loki_replay="$original"
if [[ ! -r "$original/best-ce.pt" ]]; then
    loki_replay="$e005/runs/loki-ce-e8-s0-$(basename "$out")"
    for candidate in "$e005"/runs/loki-ce-e8-s0-*; do
        if [[ -r "$candidate/last.pt" && -r "$candidate/status.json" ]] &&
                run_python -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1]))["status"] != "complete")' "$candidate/status.json"; then
            loki_replay="$candidate"
            break
        fi
    done
    if [[ ! -r "$loki_replay/last.pt" ]]; then
        printf 'Replaying LOKI through epoch 8 in its original code and profile\n'
        git worktree add --detach "$out/loki-original-code" 6c92da0d054a6039bc633898fc90e6aea53c7000
        (
            cd "$out/loki-original-code"
            export PYTHONPATH="$PWD/src"
            run_python -c '
import wandb
from pedestrian_behavior.experiments import e005_run

init = wandb.init
wandb.init = lambda **kwargs: init(**(kwargs | {"mode": "offline"}))
e005_run.SETTINGS = e005_run.SETTINGS | {"epochs": 8}
e005_run.main()
' --arm g-rgb-utonia --device cuda --cache "$e005/loki-cache-full-20261117" \
                --outputs-root "$outputs" --output "$loki_replay"
        )
    fi
fi

run_python scripts/extract-e006c-paper-min-ce.py --outputs-root "$outputs" \
    --training-root "$e005/runs/modality-ablation-20261130-170414" --road-cache "$road_cache" \
    --loki-epoch8-run "$loki_replay" --domain-run "$domain_run" --output "$out/extraction"
run_python scripts/run-e006c-paper-min-ce.py --features-manifest "$out/extraction/manifest.json" \
    --fold-plan "$inputs/fold-plan.json" --budget-reference "$inputs" \
    --rule-reference "$inputs/tsiakas-five-folds.json" --output "$out/euro-pvi"
printf '\nPaper evaluation complete at %s\n' "$(date -Is)"
