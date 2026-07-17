#!/usr/bin/env bash
# Downloads the Fashionpedia validation/test image set — the exact link
# provided in the assignment PDF — plus its matching attribute annotations
# (useful as auxiliary ground truth if you later want to validate the
# detector/embedder against Fashionpedia's own labels).
set -euo pipefail

DATA_DIR="$(dirname "$0")/../data/raw"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "Downloading Fashionpedia val/test images..."
wget -c https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip

echo "Downloading matching attribute annotations..."
wget -c https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json

echo "Extracting images..."
unzip -q -o val_test2020.zip -d val_test2020

echo "Done. Images are in ${DATA_DIR}/val_test2020"
echo "Run the indexer with:"
echo "  python -m indexer.build_index --images data/raw/val_test2020"
