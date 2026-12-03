#!/bin/bash
# SC3 BF16全年度実験: 台2（114, 115, 116, 117）
# temp=0.3, n_samples=3, seed=42, timeout=300
# v3プロンプトのみ
set -e
cd /home/ubuntu/jmle-gemma4-runpod
mkdir -p answers
sudo chown -R ubuntu:ubuntu answers/

EXAMS="114 115 116 117"
BLOCKS="A B C D E F"

for EXAM in $EXAMS; do
  for BLOCK in $BLOCKS; do
    echo "$(date) Starting ${EXAM}${BLOCK}..."
    python3 main.py questions/${EXAM}${BLOCK}_json.json \
      --model_name "ollama-gemma4-16k-bf16:latest" \
      --exp ${EXAM}${BLOCK}_v3_sc3_bf16 \
      --prompt_file prompts/v3_principles.md \
      --n_samples 3 --temperature 0.3 --seed 42 --timeout 300
    echo "$(date) Finished ${EXAM}${BLOCK}"

    # ブロック完了後チェック: ファイル存在・サイズ・JSON valid
    F="answers/${EXAM}${BLOCK}_v3_sc3_bf16.json"
    if [ ! -f "$F" ]; then
      echo "ERROR: $F not found!"
    elif [ ! -s "$F" ]; then
      echo "ERROR: $F is empty!"
    else
      python3 -c "import json; d=json.load(open('$F')); print(f'  CHECK OK: {len(d[\"results\"])} questions in $F')" 2>&1 || echo "ERROR: $F is invalid JSON!"
    fi
  done
  echo "$(date) === ${EXAM}回 全ブロック完了 ==="
  echo "Current sc3 files:"
  ls -la answers/*sc3*.json 2>/dev/null | wc -l
done

echo "$(date) ALL DONE - Instance 2"
echo "=== Final verification ==="
echo "Total sc3 files: $(ls answers/*sc3*.json 2>/dev/null | wc -l) (expected: 24)"
for f in answers/*sc3*.json; do
  python3 -c "import json; d=json.load(open('$f')); print(f'{len(d[\"results\"]):>3} q: $f')" 2>&1 || echo "BROKEN: $f"
done
touch /tmp/sc3_complete.marker
