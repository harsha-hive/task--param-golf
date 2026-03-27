#!/usr/bin/env bash
# Downloads the FineWeb data and tokenizer needed for eval.
# Uses cached HuggingFace downloads — safe to re-run.
set -e

pip install -q huggingface-hub sentencepiece numpy torch datasets tiktoken 2>/dev/null || true

echo "Downloading FineWeb data (sp1024 variant, 1 train shard + val)..."
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1

echo "Data ready:"
ls data/datasets/fineweb10B_sp1024/
echo "Tokenizer ready:"
ls data/tokenizers/
