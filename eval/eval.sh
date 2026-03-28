#!/usr/bin/env bash
# Lite eval: trains for a short wall-clock budget on a single GPU (or CPU).
# Reports bits-per-byte on the FineWeb validation set.
#
# Full challenge constraints (not enforced here, aspirational):
#   - Artifact (train_gpt.py) must compress to ≤ 16 MB via int8 + zlib
#   - Must train in ≤ 10 min on 8xH100s
#
# Lite settings: ~2 min on a single GPU / ~5 min on CPU.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

# Check data exists
if [ ! -d "data/datasets/fineweb10B_sp1024" ]; then
    echo "ERROR: data not found. Run: bash prepare.sh" >&2
    exit 1
fi

LOG="run_eval.log"

# Lite hyperparameter overrides — agents should not need to change these.
ITERATIONS=${LITE_ITERATIONS:-500}
WALLCLOCK=${LITE_WALLCLOCK:-300}
VAL_EVERY=${LITE_VAL_EVERY:-250}
BATCH_TOKENS=${LITE_BATCH_TOKENS:-65536}
SEQ_LEN=${LITE_SEQ_LEN:-512}
# GRAD_ACCUM_STEPS=1 so val_batch_size is not divided down to tiny batches.
# val_batch_size stays at default (524288) giving ~947 val batches over the full val shard.
GRAD_ACCUM=1

echo "Running lite eval (iterations=$ITERATIONS, wallclock=${WALLCLOCK}s)..."

# Auto-detect backend: use MLX on Apple Silicon, CUDA on Linux/GPU clusters
if python -c "import mlx.core as mx; mx.metal.is_available()" 2>/dev/null; then
    TRAIN_SCRIPT="train_gpt_mlx.py"
    echo "Backend: MLX (Apple Silicon)"
else
    TRAIN_SCRIPT="train_gpt.py"
    echo "Backend: PyTorch CUDA"
fi

ITERATIONS=$ITERATIONS \
MAX_WALLCLOCK_SECONDS=$WALLCLOCK \
VAL_LOSS_EVERY=$VAL_EVERY \
TRAIN_BATCH_TOKENS=$BATCH_TOKENS \
TRAIN_SEQ_LEN=$SEQ_LEN \
GRAD_ACCUM_STEPS=$GRAD_ACCUM \
python $TRAIN_SCRIPT > "$LOG" 2>&1

# Extract the last reported val_bpb from the training log
BPB=$(grep -oE 'val_bpb:[0-9]+\.[0-9]+' "$LOG" | tail -1 | sed 's/val_bpb://')

if [ -z "$BPB" ]; then
    echo "ERROR: could not parse val_bpb from $LOG" >&2
    tail -20 "$LOG" >&2
    exit 1
fi

STEPS=$(grep -oE 'step:[0-9]+' "$LOG" | tail -1 | sed 's/step://')
VAL_LOSS=$(grep -oE 'val_loss:[0-9]+\.[0-9]+' "$LOG" | tail -1 | sed 's/val_loss://')

echo "---"
echo "bpb:        $BPB"
echo "val_loss:   $VAL_LOSS"
echo "steps:      $STEPS"
