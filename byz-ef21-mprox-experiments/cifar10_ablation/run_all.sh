#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python}"
OUT="${OUT:-results/cifar10_resnet20}"
"$PYTHON" -u -B run_experiments.py --out "$OUT" --download --target-accuracies 0.60 0.70 0.80 "$@"
"$PYTHON" -B plot_results.py --input "$OUT/manifest.json" --out "$OUT/figures"
