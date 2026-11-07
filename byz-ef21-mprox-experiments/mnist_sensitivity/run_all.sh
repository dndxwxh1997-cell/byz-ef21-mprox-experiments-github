#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python}"
OUT="${OUT:-results/mnist_sensitivity}"
DATA_ROOT="${DATA_ROOT:-data/MNIST}"
"$PYTHON" -u -B run_experiments.py --out "$OUT" --data-root "$DATA_ROOT" "$@"
if [[ -f "$OUT/figures/export_provenance.json" ]]; then
  echo "Existing figures preserved: $OUT/figures; use plot_results.py --out NEW_DIRECTORY to redraw."
else
  "$PYTHON" -B plot_results.py --input "$OUT/manifest.json" --out "$OUT/figures"
fi
