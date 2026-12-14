# JMLE-Gemma4: Accuracy of an 8B Open-Weight LLM on Japan's Medical Licensing Examination

Code and data for:

> **Accuracy of an 8-Billion-Parameter Open-Weight LLM on Eight Years of Japan's Medical Licensing Examination Without Fine-Tuning: Effects of a Clinical Reasoning Prompt and Self-Consistency**
> Mizuki Shirai. SSRN, abstract ID 6619538 (corrected version). https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6619538

The paper is [`manuscript.pdf`](manuscript.pdf).

## Correction Notice

On December 9, 2026, this repository was updated together with a corrected version of the paper first posted on SSRN on May 4, 2026. The original release is preserved under the tag `v1.0-as-posted`. The Correction Notice of `manuscript.pdf` describes the changes; the main ones are below.

- The original title, abstract and README stated that the model "Passes" the JMLE and gave counts of examinations "passed". Those counts applied accuracy thresholds of 80% for mandatory and 70% for general questions. These thresholds are not the official criteria: the official criteria count points, with three points for each clinical question of the mandatory section, and also limit the number of prohibited choices selected. Prohibited choices were not evaluated in this study. The corrected version reports accuracy and lists the model's reference points next to the official passing scores without judging whether the criteria were met.
- The original version attributed those thresholds to Kasai et al. (IgakuQA). Kasai et al. stated them as 80% and 70% of the points, in which each clinical question of the mandatory section carries three points, together with a limit on prohibited choices; the original version applied them to the proportion of correct answers. Kasai et al. also included image questions by giving the model their text only, as this study did, whereas the original version stated that they had excluded them.
- Several descriptions of the methods did not match the code. The per-question timeout was 120 seconds for raw and v3 and 300 seconds for SC3. A three-way split of the SC3 samples was resolved by the highest confidence, and by the earliest sample when the confidences were equal. The quantization comparison used Q4_K_M, so not every experiment used BF16. The raw condition was described as having no task-specific prompt; its system message also assigned the role of an assistant that solves JMLE questions. The 117th and 118th examinations came from KokushiMD-10, not from IgakuQA119.
- The original version stated that the experimental design, data collection and analysis were the sole work of the author; under the author's direction, Claude also drafted the manuscript, converted the question data for the solver, and wrote code and the text of the clinical reasoning prompts. The corrected version describes this use of Claude, and its limitations list the choices made after seeing results on the evaluated examinations and the approaches tried during development that are not reported. The original version also named the 120th examination as a future evaluation, although it had already been run and was left out after its results had been seen.
- For the 119th examination with the v3 prompt, the corrected version uses the run made together with the other examinations and reports the earlier run, used in the original version, alongside it.
- Every result of the corrected version (accuracy, points, counts, statistics and figures) is computed from three data tables by the scripts in `scripts/`, except what the paper's Limitations section says about runs that are not in this repository; the settings come from the run scripts in `runs/` and the records in `data/answer_sources.csv`, and the paper names those that come from the project's working notes instead. Questions that the Ministry of Health, Labour and Welfare removed from scoring are excluded, numerical answers are scored by their answer boxes, and the figures are drawn from the computed numbers instead of hand-entered values.
- Files of the original release that the corrected version replaces were removed: `manuscript.md`, `figures/`, `results/`, `scripts/compute_statistics.py` and `scripts/generate_pdf.py`.
- The original release did not carry the license notice of IgakuQA119, from which the code in `src/` was adapted; it was added as `LICENSE-IgakuQA119`, and the files changed from IgakuQA119 now say so in their first lines (comments only; the code is unchanged).

## Summary

Gemma 4 E4B-IT (8 billion total parameters) was evaluated on the questions of eight JMLE administrations (112th–119th, 2018–2025) without fine-tuning, retrieval augmentation or external knowledge bases, under three conditions: the base prompt only, without clinical reasoning instructions (raw), a clinical reasoning prompt (v3), and the v3 prompt with self-consistency over three samples (SC3). The model answered most questions correctly. Self-consistency gave a small gain over the clinical reasoning prompt, whereas the prompt itself did not consistently improve accuracy over the base prompt alone. Prohibited choices were not evaluated and the questions are dataset versions of the examinations, so whether the model met the official criteria in any examination cannot be determined. The numbers are in `manuscript.pdf` and in `output/`.

## Reproducing the Numbers and Figures

`compute_numbers.py` reads only the tables in `data/`, and `generate_figures.py` reads only `output/numbers.json`.

```bash
python3 scripts/compute_numbers.py   # writes output/numbers.json, output/accuracy.csv, output/reference_points.csv
python3 scripts/generate_figures.py  # draws the three figures from output/numbers.json into output/
python3 -m unittest discover -s tests
```

`compute_numbers.py` uses the Python standard library only. `generate_figures.py` needs matplotlib and NumPy. The outputs in this repository were made with Python 3.14.3, matplotlib 3.10.8 and NumPy 2.4.2.

| File | Contents |
|------|----------|
| `data/scoring_table.csv` | One row per question: section, points, official answer key, treatment (normal, excluded from scoring, several accepted answers, scored only for examinees who answered correctly, dataset text differing from the booklet) and its source |
| `data/model_answers.csv` | The model's answer to each question for each condition and run (no question text) |
| `data/answer_sources.csv` | The original answer files behind `model_answers.csv`, with their SHA-256, the model name and the first and last answer time recorded in each |
| `data/prompt_trials.csv` | The same record for the answer files of the first and second prompt versions, tried on the 119th examination before v3 (not used for any number) |
| `data/official_thresholds.csv` | The official passing scores and maximum points of each examination |
| `output/numbers.json` | Every computed number of the paper by name, with a few more (such as counts under the original version's thresholds) |
| `output/accuracy.csv` | Accuracy per examination, condition and section |
| `output/reference_points.csv` | The model's reference points next to the official passing scores (no judgement) |

In these outputs, the condition `q4km_mps` is the run on Apple hardware that the corrected paper removed (see its Correction Notice).

`scripts/build_answers_table.py` rebuilds `data/model_answers.csv` from the original answer files, which are not included because they contain the question text.

## Running the Experiments

The answers were produced with the code in `src/` and the model served through [Ollama](https://ollama.com/). The scripts kept from the runs are in `runs/`:

- `launch_bf16_2instances.sh` started two AWS g6e.xlarge instances (NVIDIA L40S, 48 GB) from the Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04).
- `userdata_instance1.sh` and `userdata_instance2.sh` created the BF16 model with a 16k context and ran raw and v3 on the 112th–115th and 116th–119th examinations, respectively.
- `run_sc3_instance1.sh` and `run_sc3_instance2.sh` ran SC3, and `run_vision_sc3_119.sh` ran the image input pilot on the 119th examination.
- No script was kept for the earlier run of the 119th examination with v3 or for the Q4_K_M runs. The model name and the times of the first and last answers of every run are in `data/answer_sources.csv`.

The scripts call `main.py` at the top of the solver's folder, and their paths are those of the machines of the runs. In this repository the solver's code is in `src/` and runs from the repository root as `python -m src.main`:

```bash
# Create the Ollama model with a 16k context (BF16)
ollama create gemma4-16k-bf16 -f Modelfile

pip install openai tqdm anthropic python-dotenv matplotlib pandas seaborn

# Raw (base prompt only)
python -m src.main <questions.json> --model_name "ollama-gemma4-16k-bf16:latest" \
  --exp <experiment_name> --temperature 0 --seed 42 --timeout 120

# v3 prompt
python -m src.main <questions.json> --model_name "ollama-gemma4-16k-bf16:latest" \
  --exp <experiment_name> --temperature 0 --seed 42 --timeout 120 \
  --prompt_file prompts/v3_principles.md

# SC3 (self-consistency, three samples); the image input pilot adds --supports_vision true
python -m src.main <questions.json> --model_name "ollama-gemma4-16k-bf16:latest" \
  --exp <experiment_name> --temperature 0.3 --seed 42 --n_samples 3 --timeout 300 \
  --prompt_file prompts/v3_principles.md
```

`prompts/v1_principles.md` and `prompts/v2_principles.md` are the first and second versions of the prompt, tried on the 119th examination before v3 (`data/prompt_trials.csv`). `src/grade_answers.py` is the grading used for the original version. The corrected version is scored by `scripts/scoring.py` against `data/scoring_table.csv`.

For the image input pilot, the solver looks for the images of each question as `images/<question number>.png` or `.jpg`, or with `-<n>` before the extension, in the folder it runs from. The images are not included in this repository, and the public IgakuQA119 does not include those of 119C15 and 119C22. When no image file is found, the solver prints a warning and sends the question as text only, without an error.

## Evaluation Data

The question texts are not included. The solver reads one JSON file per examination block in the format that `src/main.py` reads; those files are not included either. The questions come from:
- [IgakuQA](https://github.com/jungokasai/IgakuQA) (112th–116th)
- [KokushiMD-10](https://huggingface.co/datasets/humanalysis-square/KokushiMD-10) (117th–118th)
- [IgakuQA119](https://github.com/naoto-iwase/IgakuQA119) (119th)

The answer keys (except those of the three questions whose dataset text differs from the booklet, which come from the dataset), scoring treatments and passing scores come from the Ministry of Health, Labour and Welfare (https://www.mhlw.go.jp/), used under its Public Data License (PDL1.0). The page of each value is in the `key_source`, `points_source` and `source` columns. These tables were compiled and edited from those pages for this study; they were not made by the ministry.

## Repository Structure

```
├── manuscript.pdf         # The corrected paper
├── Modelfile              # Ollama model configuration
├── prompts/
│   ├── v1_principles.md   # First version of the prompt (Japanese)
│   ├── v2_principles.md   # Second version
│   └── v3_principles.md   # Clinical reasoning prompt of the paper (Japanese)
├── data/                  # Scoring table, model answers, official passing scores
├── scripts/               # Scoring, computation of the numbers, figures
├── tests/                 # Tests of the scoring, the numbers and the figures
├── output/                # Computed numbers and tables (figures are drawn here)
├── runs/                  # Scripts kept from the runs
└── src/                   # Code that ran the experiments
```

## License

MIT (`LICENSE`). The code in `src/` was adapted, with changes, from [IgakuQA119](https://github.com/naoto-iwase/IgakuQA119), Copyright 2025 Naoto Iwase, except `knn_retriever.py` and `rag_retriever.py`, which were not in the copy of IgakuQA119 used. The four files changed from IgakuQA119 (`main.py`, `grading_logic.py`, `llm_solver.py` and `process_llm_output.py`) say so in their first lines. The copy of IgakuQA119 used for this study carried the Apache License 2.0, which is in `LICENSE-IgakuQA119`; IgakuQA119 is now distributed under the MIT License.

## Citation

```bibtex
@misc{shirai2026jmle-gemma4,
  title={Accuracy of an 8-Billion-Parameter Open-Weight LLM on Eight Years of Japan's Medical Licensing Examination Without Fine-Tuning: Effects of a Clinical Reasoning Prompt and Self-Consistency},
  author={Shirai, Mizuki},
  year={2026},
  howpublished={SSRN},
  note={Abstract ID 6619538, corrected version},
  url={https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6619538}
}
```
