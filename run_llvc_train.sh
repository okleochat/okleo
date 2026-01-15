#!/usr/bin/env bash
set -e
set -o pipefail

# 🔒 Force unbuffered output
export PYTHONUNBUFFERED=1

# 🔒 CUDA + PyTorch stability
export CUDA_VISIBLE_DEVICES=0
export TORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# 🔒 Ensure Python can find everything
export BASE_DIR="/home/jeoffreyduke/voice-engine"
export PYTHONPATH="$BASE_DIR:$BASE_DIR/LLVC:$PYTHONPATH"

# 🔒 Activate venv explicitly
source "$BASE_DIR/venv/bin/activate"

cd "$BASE_DIR"

# 🔍 Log EVERYTHING
exec python LLVC/train.py \
  --dir data/tom_hardy-M0cZAUOSEoM3fOMIeU8cUDLcsXy1 \
  2>&1 | tee logs/llvc_train_full.log
