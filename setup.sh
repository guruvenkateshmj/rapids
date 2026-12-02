#!/bin/bash
# setup.sh
# One-time setup: creates a virtual environment, installs dependencies,
# downloads Sen1Floods11, and runs the full pipeline.
#
# Usage: bash setup.sh
#
# Note: Sen1Floods11 requires a free Hugging Face account and accepting
# the dataset terms at:
# https://huggingface.co/datasets/cloudtostreet/Sen1Floods11

set -e
set -o pipefail

echo "=== 1. Python environment ==="
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

echo ""
echo "=== 2. Data ==="
echo "Sen1Floods11 requires a free Hugging Face account."
echo ""
echo "Before continuing:"
echo "  1. Accept the dataset terms at:"
echo "     https://huggingface.co/datasets/cloudtostreet/Sen1Floods11"
echo "  2. Log in with:  huggingface-cli login"
echo ""
read -rp "Press Enter once you are logged in to Hugging Face..."

python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='cloudtostreet/Sen1Floods11',
    repo_type='dataset',
    local_dir='data/sen1floods11_v1.1'
)
print('Download complete.')
"

echo ""
echo "=== 3. Pipeline ==="
bash run_all.sh

echo ""
echo "=== Done. Results in results/, figures in figures/ ==="
