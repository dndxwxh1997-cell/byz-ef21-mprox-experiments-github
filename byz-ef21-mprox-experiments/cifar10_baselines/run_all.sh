#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python}"
OUT="${OUT:-results/cifar10_resnet20_baselines}"
if [[ -z "${DATA_ROOT:-}" ]]; then
  DATA_ROOT="data/CIFAR10"
  if [[ ! -d "$DATA_ROOT/cifar-10-batches-py" && -d "../cifar10_ablation/data/CIFAR10/cifar-10-batches-py" ]]; then
    DATA_ROOT="../cifar10_ablation/data/CIFAR10"
  fi
fi
"$PYTHON" -u -B run_experiments.py --out "$OUT" --data-root "$DATA_ROOT" --download \
  --target-accuracies 0.60 0.70 0.80 "$@"
# The plotting program requires all eight groups, five methods and three seeds.
"$PYTHON" -B plot_results.py --input "$OUT/manifest.json" --out "$OUT/figures"
