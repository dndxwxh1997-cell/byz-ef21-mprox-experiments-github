#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python}"
OUT="${OUT:-results/mnist_ablation}"
DATA_ROOT="${DATA_ROOT:-data}"
for arg in "$@"; do
    case "$arg" in
        --out|--out=*) echo "Set OUT to choose the output directory." >&2; exit 2 ;;
    esac
done
"$PYTHON" -u -B run_experiments.py --out "$OUT" --data-root "$DATA_ROOT" "$@"
if [[ -s "$OUT/figures/test_accuracy_vs_round.pdf" ]]; then
    echo "Figures already exist in $OUT/figures"
else
    "$PYTHON" -B plot_results.py --input "$OUT/manifest.json" --out "$OUT/figures"
fi
