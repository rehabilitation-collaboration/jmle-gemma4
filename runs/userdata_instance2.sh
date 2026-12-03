#!/bin/bash
set -ex
export HOME=/home/ubuntu
exec > /var/log/user-data.log 2>&1

# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
systemctl enable ollama && systemctl start ollama
sleep 15

# Pull BF16 model and create 16k context variant
ollama pull gemma4:e4b-it-bf16
cat > /tmp/Modelfile << 'MF'
FROM gemma4:e4b-it-bf16
PARAMETER num_ctx 16384
MF
ollama create gemma4-16k-bf16 -f /tmp/Modelfile

# Clone repo
cd /home/ubuntu
git clone https://github.com/rehabilitation-collaboration/jmle-gemma4-runpod.git
cd jmle-gemma4-runpod
pip3 install openai python-dotenv tqdm anthropic pandas matplotlib seaborn
sudo chown -R ubuntu:ubuntu answers/

# Instance 2: years 116-119
# Condition A: BF16 v3 (with prompt)
for YEAR in 116 117 118 119; do
  for BLOCK in A B C D E F; do
    python3 main.py questions/${YEAR}${BLOCK}_json.json \
      --model_name "ollama-gemma4-16k-bf16:latest" \
      --exp "${YEAR}${BLOCK}_v3_standalone_bf16" \
      --temperature 0 --seed 42 --timeout 120 \
      --prompt_file prompts/v3_principles.md
  done
done

# Condition B: BF16 raw (no prompt)
for YEAR in 116 117 118 119; do
  for BLOCK in A B C D E F; do
    python3 main.py questions/${YEAR}${BLOCK}_json.json \
      --model_name "ollama-gemma4-16k-bf16:latest" \
      --exp "${YEAR}${BLOCK}_raw_standalone_bf16" \
      --temperature 0 --seed 42 --timeout 120
  done
done

touch /tmp/complete.marker
