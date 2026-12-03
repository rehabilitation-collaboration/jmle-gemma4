#!/bin/bash
# 119回 画像ありSC3実験 — supports_vision=True, 画像問題のみ
# Usage: bash run_vision_sc3_119.sh [1|2]
#   1 = 台1 (A,B,C blocks)
#   2 = 台2 (D,E,F blocks)
set -euo pipefail

INSTANCE=${1:?'Usage: bash run_vision_sc3_119.sh [1|2]'}

cd /home/ubuntu/IgakuQA119

# Create output directory
mkdir -p answers/sc3_bf16_vision

if [ "$INSTANCE" = "1" ]; then
    BLOCKS="A B C"
elif [ "$INSTANCE" = "2" ]; then
    BLOCKS="D E F"
else
    echo "ERROR: argument must be 1 or 2"
    exit 1
fi

MODEL="ollama-gemma4-16k-bf16:latest"

for BLOCK in $BLOCKS; do
    EXP="sc3_bf16_vision/119${BLOCK}_v3_sc3_bf16_vision"
    QFILE="questions/119${BLOCK}_img_only.json"

    echo "=== Starting 119${BLOCK} vision SC3 at $(date) ==="

    python3 main.py "$QFILE" \
        --model_name "$MODEL" \
        --prompt_file prompts/v3_principles.md \
        --exp "$EXP" \
        --temperature 0.3 \
        --seed 42 \
        --n_samples 3 \
        --timeout 300 \
        --supports_vision true \
        --resume

    # Verify output
    OUTFILE="answers/${EXP}.json"
    if [ -f "$OUTFILE" ]; then
        SIZE=$(stat -c%s "$OUTFILE" 2>/dev/null || stat -f%z "$OUTFILE")
        python3 -c "import json; d=json.load(open('$OUTFILE')); print(f'  OK: {len(d[\"results\"])} questions, {SIZE} bytes')"
    else
        echo "  ERROR: $OUTFILE not found!"
    fi

    echo "=== Finished 119${BLOCK} at $(date) ==="
done

echo "=== ALL DONE at $(date) ==="
