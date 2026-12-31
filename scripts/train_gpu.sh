#!/usr/bin/env bash
# Train the TinyStories model on an NVIDIA GPU under Linux or WSL2, then export
# it for the web page.
#
#   scripts/train_gpu.sh
#   MAX_MB=500 STEPS=5000 scripts/train_gpu.sh
#   COMPILE=1 scripts/train_gpu.sh        # torch.compile, needs gcc
#
# Safe to re-run: finished steps are skipped and training resumes from the
# last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/rtx4060.json}
CUDA=${CUDA:-cu128}
MAX_MB=${MAX_MB:-}
STEPS=${STEPS:-}
COMPILE=${COMPILE:-}
PY=.venv/bin/python

step() { printf '\n== %s\n' "$1"; }

if [[ -z "${SKIP_INSTALL:-}" ]]; then
    if [[ ! -x $PY ]]; then
        step "Creating .venv"
        python3 -m venv .venv
    fi
    step "Installing PyTorch ($CUDA)"
    $PY -m pip install --upgrade pip
    $PY -m pip install torch --index-url "https://download.pytorch.org/whl/$CUDA"
    step "Installing glassbox"
    $PY -m pip install -e .
fi

step "Checking the GPU"
$PY -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see a CUDA GPU'; print(torch.__version__, torch.cuda.get_device_name(0))"

step "Downloading TinyStories"
$PY scripts/get_tinystories.py ${MAX_MB:+--max-mb "$MAX_MB"}

step "Training (the first run also tokenizes the data, a few minutes)"
$PY -m glassbox.train "$CONFIG" ${STEPS:+--steps "$STEPS"} ${COMPILE:+--compile}

name=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['name'])" "$CONFIG")
step "Exporting to web/public/models/$name.gbx"
$PY -m glassbox.export "runs/$name/model.pt" "web/public/models/$name.gbx"
step "Running the analysis"
mkdir -p web/public/results
$PY -m glassbox.analyze "runs/$name/model.pt" --out "web/public/results/$name.json"

printf '\nDone. Model: web/public/models/%s.gbx  Results: web/public/results/%s.json\n' "$name" "$name"
