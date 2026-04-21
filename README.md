# JMLE-Gemma4: An 8B Open-Weight LLM Passes Japan's Medical Licensing Examination

Replication code and results for:

> **An 8-Billion-Parameter Open-Weight LLM Passes Japan's Medical Licensing Examination Without Fine-Tuning: Prompt Engineering and Inference-Time Scaling Achieve 5/8 Pass Rate**

## Key Results

Gemma 4 E4B (8B parameters, BF16 precision) achieves passing scores on 5 of 8 JMLE years (112th-119th, 2018-2025) using only prompt engineering and self-consistency decoding — no fine-tuning, RAG, or external knowledge bases.

| Condition | Pass Rate |
|-----------|-----------|
| Raw (no prompt) | 3/8 |
| v3 prompt | 4/8 |
| SC3 (self-consistency, n=3) | **5/8** |

## Requirements

- [Ollama](https://ollama.com/) with Gemma 4 E4B-IT BF16
- Python 3.10+
- GPU with ≥16 GB VRAM (or Apple Silicon with ≥24 GB unified memory)

## Setup

```bash
# Create Ollama model with 16k context
ollama create gemma4-16k-bf16 -f Modelfile

# Install Python dependencies
pip install openai tqdm anthropic python-dotenv matplotlib pandas seaborn
```

## Running Experiments

### Deterministic (temperature=0)

```bash
cd src
python main.py <questions.json> \
  --model_name "ollama-gemma4-16k-bf16:latest" \
  --exp <experiment_name> \
  --temperature 0 --seed 42 --n_samples 1 --timeout 300 \
  --prompt_file ../prompts/v3_principles.md
```

### Self-Consistency (SC3, temperature=0.3, n=3)

```bash
cd src
python main.py <questions.json> \
  --model_name "ollama-gemma4-16k-bf16:latest" \
  --exp <experiment_name> \
  --temperature 0.3 --seed 42 --n_samples 3 --timeout 300 \
  --prompt_file ../prompts/v3_principles.md
```

### Grading

```bash
python grade_answers.py -j <answers.json> -a <correct_answers.csv> -e <experiment_name>
```

## Evaluation Data

Questions are from publicly available sources:
- [IgakuQA](https://github.com/jungokasai/IgakuQA) (112th-116th)
- [IgakuQA119](https://github.com/naoto-iwase/IgakuQA119) (117th-119th)

## Repository Structure

```
├── manuscript.md          # Full paper text
├── Modelfile              # Ollama model configuration
├── prompts/               # Prompt templates
│   └── v3_principles.md   # Clinical reasoning prompt (used in paper)
├── src/                   # Execution and grading code
│   ├── main.py            # Main experiment runner
│   ├── grade_answers.py   # Answer grading script
│   └── *.py               # Supporting modules
├── scripts/               # Analysis and figure generation
├── results/               # Grading results (CSV)
└── figures/               # Paper figures (PNG)
```

## License

MIT

## Citation

```bibtex
@article{shirai2026jmle-gemma4,
  title={An 8-Billion-Parameter Open-Weight LLM Passes Japan's Medical Licensing Examination Without Fine-Tuning: Prompt Engineering and Inference-Time Scaling Achieve 5/8 Pass Rate},
  author={Shirai, Mizuki},
  year={2026},
  journal={arXiv preprint}
}
```
