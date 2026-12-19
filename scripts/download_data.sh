#!/usr/bin/env bash
# Downloads the Wayfair WANDS dataset (product.csv, query.csv, label.csv) into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
base=https://raw.githubusercontent.com/wayfair/WANDS/main/dataset
for f in product.csv query.csv label.csv; do
  [ -f "data/$f" ] || curl -fL "$base/$f" -o "data/$f"
done
echo "WANDS ready in data/"
