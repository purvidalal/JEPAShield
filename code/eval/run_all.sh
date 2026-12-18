#!/usr/bin/env bash
# Usage: bash run_all.sh <data_root>   (data_root holds runs/, results/, datasets/)
set -euo pipefail
ROOT="${1:?give the folder that holds runs/ results/ datasets/}"
cd "$(dirname "$0")"

python reeval.py --root "$ROOT" --out eval_results.csv
python aggregate.py --eval eval_results.csv --outdir report

# image quality for every protected dataset present (everything except clean/test and cleanup copies)
PROT=$(ls "$ROOT"/datasets/cifar10_*.npz | grep -v -E "_(clean|test)\.npz$|_(jpeg10|blur|resize16)\.npz$" || true)
if [ -n "$PROT" ]; then
  python image_quality.py --clean "$ROOT/datasets/cifar10_clean.npz" --protected $PROT --out report/image_quality.csv
fi

python figures.py report
echo "Done: see report/results.md"
