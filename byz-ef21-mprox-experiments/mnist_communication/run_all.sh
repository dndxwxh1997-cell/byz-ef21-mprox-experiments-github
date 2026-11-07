#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python}"
OUT="${OUT:-results/mnist_cnn_communication}"
FIGURES_OUT="${FIGURES_OUT:-$OUT/figures}"

for arg in "$@"; do
    case "$arg" in
        --out|--out=*) echo "Set OUT to choose a different result directory." >&2; exit 2 ;;
    esac
done

"$PYTHON" -u -B run_experiments.py --out "$OUT" "$@"

if [[ -s "$FIGURES_OUT/train_accuracy_vs_communication.pdf" &&
      -s "$FIGURES_OUT/train_accuracy_vs_communication.png" &&
      -s "$FIGURES_OUT/curves_by_seed.csv" &&
      -s "$FIGURES_OUT/curves_mean_sd.csv" ]]; then
    echo "Figures already exist in $FIGURES_OUT"
else
    "$PYTHON" -B plot_results.py --input "$OUT/manifest.json" --out "$FIGURES_OUT"
fi
