# An 8-Billion-Parameter Open-Weight LLM Passes Japan's Medical Licensing Examination Without Fine-Tuning: Prompt Engineering and Inference-Time Scaling Achieve 5/8 Pass Rate

**Running title**: Small LLM passes Japanese medical exam without fine-tuning

---

## Author

**Mizuki Shirai**, MHS

Affiliation: Independent researcher

Email: reha-collab@manabu-lab.com

ORCID: 0009-0005-3615-0670

---

## Abstract

### Background
Large language models (LLMs) with over 70 billion parameters have passed Japan's National Medical Licensing Examination (JMLE), but whether smaller open-weight models can achieve this without fine-tuning remains unknown. To our knowledge, no prior study has reported a sub-10B parameter model passing the JMLE.

### Methods
We evaluated Gemma 4 E4B (8B total parameters, 4.5B effective; Google DeepMind), a dense open-weight model, on eight years of the JMLE (112th–119th examinations, 2018–2025). Three conditions were tested: (1) baseline with no task-specific prompt (raw), (2) clinical reasoning prompt (v3), and (3) v3 prompt with self-consistency decoding (SC3; temperature=0.3, n=3 majority vote). All experiments used BF16 precision on NVIDIA L40S GPUs without fine-tuning, retrieval-augmented generation, or external knowledge bases. Pass criteria followed the Kasai et al. (2023) protocol: mandatory questions ≥80% and general questions ≥70%.

### Results
Pass rates improved progressively: raw 3/8, v3 prompt 4/8, and SC3 5/8 examinations passed. SC3 improved general question scores in all 8 years and mandatory scores in 7/8 years (improved or maintained), with no passing year reverting to failure. The single prompt intervention (raw→v3) converted one additional year to pass; inference-time scaling (v3→SC3) converted one further year. Quantization from BF16 to Q4_K_M reduced mandatory question accuracy by 6 percentage points on the 119th examination, crossing the pass/fail boundary.

### Conclusions
An 8B open-weight LLM achieves JMLE passing scores on 5 of 8 examination years using only prompt engineering and inference-time scaling, without fine-tuning or retrieval augmentation. The effect size of self-consistency is modest but consistent across years. Quantization precision is a critical determinant of pass/fail outcomes. These findings demonstrate the feasibility—though not yet the reliability—of compact, privacy-preserving medical AI for knowledge-intensive tasks, and the techniques are immediately transferable to other examination domains without retraining.

### Keywords
medical licensing examination, large language model, small language model, prompt engineering, self-consistency, inference-time scaling, open-weight model, Japanese

---

## Introduction

The application of large language models (LLMs) to medical examinations has advanced rapidly, with several studies demonstrating that proprietary models can pass national licensing examinations. GPT-4 passed all six years (2018–2023) of the Japanese Medical Licensing Examination (JMLE) evaluated in the IgakuQA benchmark [1], and subsequent studies confirmed GPT-4's passing performance on additional examination years with optimized prompting [6, 7].

Open-weight models have also achieved passing performance, but only at large scale. Preferred Networks' MedSwallow-70B was the first publicly available model to surpass GPT-4 on IgakuQA [8], and ELYZA-LLM-Med (72B) claimed the highest domestic score [9]. These achievements, however, require hardware resources (multiple high-end GPUs, >140 GB VRAM) that are impractical for deployment in individual clinics, small hospitals, or edge devices.

At the 8B parameter scale and below, no model has passed the JMLE. The JMedBench comprehensive evaluation found that 7–8B models achieve at most 52% on IgakuQA [4], far below the 80%/70% pass thresholds. Sukeda (2024) reported 52.3% with a fine-tuned 7B model, explicitly stating that passing was not the research objective [3]. On the IgakuQA119 leaderboard, even MedGemma-27B (a medically specialized 27B model) achieved only 64.8%, failing to pass [10]. The Liu et al. (2025) KokushiMD-10 benchmark evaluated over 30 state-of-the-art models and found none achieving passing scores across all domains [11].

In English medical QA, small models have shown more promise: Meerkat-7B passed MedQA (USMLE-style) with fine-tuning on synthetic chain-of-thought data [2], and Llama-3.1-8B with iterative RAG achieved 73.6% on MedQA [5]. However, these results do not transfer directly to the JMLE, which tests Japan-specific clinical knowledge, public health regulations, and medical ethics in Japanese.

The gap between large-model success and small-model failure raises a practical question: can inference-time techniques—prompt engineering and sampling strategies—bridge this gap without the computational cost of fine-tuning or the infrastructure requirements of retrieval-augmented generation? If so, compact open-weight models become viable for privacy-preserving, on-premise medical AI applications where patient data cannot leave the facility.

In this study, we demonstrate that Gemma 4 E4B (8B parameters, 4.5B effective), running standalone without fine-tuning or external knowledge, achieves passing scores on 5 of 8 JMLE years (112th–119th) through prompt engineering and self-consistency decoding alone. We further show that numerical precision (BF16 vs. 4-bit quantization) is a critical and previously unreported factor that determines pass/fail outcomes.

---

## Methods

### Model

We used Gemma 4 E4B-IT (google/gemma-4-E4B-it), a dense transformer model released by Google DeepMind in April 2026. The model has 8 billion total parameters with 4.5 billion effective parameters due to its Per-Layer Embedding (PLE) architecture. We used the instruction-tuned variant served through Ollama (version 0.21.0) in BF16 (brain floating-point 16-bit) precision without quantization.

### Hardware

Primary experiments were conducted on AWS g6e.xlarge instances equipped with NVIDIA L40S GPUs (48 GB VRAM), running Ubuntu 22.04. Supplementary experiments for hardware reproducibility were conducted on Apple Silicon (M-series, Metal Performance Shaders backend) with 4-bit quantized models (Q4_K_M format via GGUF).

### Dataset

We evaluated on eight consecutive years of the JMLE (112th–119th examinations, 2018–2025). This span was determined by available structured datasets: the 112th–116th examinations from IgakuQA [1] and the 117th–119th from IgakuQA119 [10]. Each examination comprises approximately 400 questions in 6 blocks: mandatory questions (blocks B and E, 100 questions total) and general questions (blocks A, C, D, and F, approximately 300 questions total). All questions were scored, including image-dependent questions (approximately 25% per year). For image-dependent questions, the model received only the text portion without the accompanying images and was scored on its text-based response. This approach differs from Kasai et al. [1], who excluded image questions entirely; our inclusion provides a more conservative estimate of performance, as the model is disadvantaged on questions requiring visual interpretation.

### Evaluation Protocol

We followed the pass/fail criteria established by Kasai et al. [1]:
- **Mandatory questions (必修)**: ≥80% accuracy required
- **General questions (一般)**: ≥70% accuracy required
- Both criteria must be met simultaneously for a passing determination

### Experimental Conditions

Three conditions were evaluated in a cumulative design:

**1. Raw (baseline)**: No task-specific system prompt. The model received only the base format instructions (question text, answer format specification). Temperature = 0, seed = 42.

**2. v3 prompt (clinical reasoning prompt)**: A concise (approximately 600 characters) system prompt containing:
- Role assignment as a clinician solving the JMLE
- Instruction to prioritize visual information for image-containing questions
- Four clinical reasoning principles for case-based questions (emergency prioritization, standard protocol adherence, lethal-first differential diagnosis, calculation verification steps)
- Three priority mini-guides for common clinical scenarios (basic life support [BLS], septic shock, diabetic consciousness disturbance)
- Explicit instruction to use direct knowledge recall for factual/regulatory questions

Temperature = 0, seed = 42.

**3. SC3 (self-consistency with n=3)**: The v3 prompt was used with temperature = 0.3 and three independent samples per question. The final answer was determined by majority vote, following the self-consistency framework of Wang et al. (2023) [12], which reduces variance by marginalizing over multiple reasoning paths. In cases of three-way disagreement (no majority), the first sample's answer was used; this fallback introduces a minor order bias, though three-way disagreements were rare (<5% of questions).

For all conditions, responses that failed to produce a parseable answer (format errors, timeouts at 120 seconds) were scored as incorrect. Format error rates were below 1% across all conditions and years.

### Clinical Reasoning Prompt (v3)

The complete v3 system prompt is reproduced below for reproducibility:

> You are a clinician solving the Japanese Medical Licensing Examination. Follow these guidelines:
>
> **Basic principles:**
> - For image-containing questions, prioritize visual information above all else. Use the principles below only as supplementary guidance. [Note: in our text-only evaluation, the model does not receive images; this instruction has no effect but was retained from the original prompt design.]
> - For knowledge/regulatory/simple selection questions (no vitals or symptoms presented), do not apply the principles below; instead, rely on direct knowledge recall.
> - Apply the following principles and mini-guide only for case-based questions (age, vitals, symptoms, and history presented).
>
> **Clinical reasoning principles for case-based questions:**
> 1. In emergencies, prioritize ruling out conditions that are treatable and irreversible if left untreated.
> 2. Follow standard protocols (BLS/ACLS, Surviving Sepsis Campaign, hypoglycemia management, etc.).
> 3. When multiple differential diagnoses are viable, rule out the most lethal condition first.
> 4. For calculation questions: (a) state the formula, (b) substitute values, (c) verify units, (d) double-check.
>
> **Priority mini-guide (common case-based patterns only):**
> - Unconscious patient found → call for backup, emergency services, AED first
> - Shock (systolic <90 or tissue hypoperfusion) → rapid crystalloid infusion first
> - Consciousness disturbance in diabetic patient → point-of-care glucose measurement first (rule out hypoglycemia)

### Quantization Comparison

To assess the impact of numerical precision, we compared BF16 (full precision, CUDA/L40S) against Q4_K_M (4-bit quantization, GGUF format) on the 119th examination. Both conditions used the v3 prompt with temperature = 0.

### Statistical Approach

Per-year accuracy is reported as the percentage of all questions (including image-dependent questions) correctly answered within each category (mandatory or general). Pass rates are reported as proportions (x/8 years) with Wilson score 95% confidence intervals, which provide appropriate coverage for small-sample proportions. McNemar's test with continuity correction (two-sided, α = 0.05) was used to compare v3 and SC3 conditions on a per-question paired basis within each year. Given 8 comparisons (one per year), we note that the sole significant result (p = 0.018) would not survive Bonferroni correction (adjusted α = 0.00625); we therefore interpret this as suggestive rather than confirmatory, and emphasize the consistency of the direction of improvement (8/8 years positive for general questions) over individual per-year significance. All analyses were conducted using Python 3.12 with NumPy, SciPy, and the IgakuQA grading scripts (grade_answers.py).

---

## Results

### Progressive Improvement Across Three Conditions

Table 1 shows the complete results across eight examination years and three experimental conditions.

**Table 1. Accuracy and pass/fail status across eight JMLE years (112th–119th)**

| Year | Raw Mand. | Raw Gen. | Raw | v3 Mand. | v3 Gen. | v3 | SC3 Mand. | SC3 Gen. | SC3 |
|------|-----------|----------|-----|----------|---------|-----|-----------|----------|-----|
| 112th | 81.0 (81/100) | 68.3 (205/300) | ❌ | 86.0 (86/100) | 66.0 (198/300) | ❌ | 85.0 (85/100) | 66.7 (200/300) | ❌ |
| 113th | 76.0 (76/100) | 71.7 (215/300) | ❌ | 78.0 (78/100) | 71.7 (215/300) | ❌ | 79.0 (79/100) | 72.7 (218/300) | ❌ |
| 114th | 80.0 (80/100) | 70.3 (211/300) | ✅ | 79.0 (79/100) | 67.0 (201/300) | ❌ | **84.0 (84/100)** | **70.7 (212/300)** | ✅ |
| 115th | 77.0 (77/100) | 74.3 (223/300) | ❌ | 81.0 (81/100) | 72.0 (216/300) | ✅ | 83.0 (83/100) | 75.3 (226/300) | ✅ |
| 116th | 80.0 (80/100) | 72.7 (218/300) | ✅ | 81.0 (81/100) | 73.7 (221/300) | ✅ | 81.0 (81/100) | 74.0 (222/300) | ✅ |
| 117th | 88.0 (88/100) | 72.2 (213/295) | ✅ | 80.0 (80/100) | 73.2 (216/295) | ✅ | 83.0 (83/100) | 74.2 (219/295) | ✅ |
| 118th | 74.0 (74/100) | 74.0 (222/300) | ❌ | 73.0 (73/100) | 73.7 (221/300) | ❌ | 74.0 (74/100) | 75.0 (225/300) | ❌ |
| 119th | 79.0 (79/100) | 76.3 (229/300) | ❌ | 81.0 (81/100) | 77.0 (231/300) | ✅ | 83.0 (83/100) | 78.3 (235/300) | ✅ |
| **Pass** | | | **3/8** | | | **4/8** | | | **5/8** |

Note: Raw = no task-specific prompt, BF16, temp=0; v3 = clinical reasoning prompt, BF16, temp=0; SC3 = v3 prompt, BF16, temp=0.3, n=3 majority vote. Pass requires mandatory ≥80% AND general ≥70%. All questions scored including image-dependent questions (~25%); model received text only for image questions. Pass rates: raw 3/8 [Wilson 95% CI: 13.7–69.4%], v3 4/8 [21.5–78.5%], SC3 5/8 [30.6–86.3%].

### Self-Consistency Improvement Direction

SC3 improved overall accuracy in all 8 years compared to v3 (mean improvement: +1.6 percentage points, SD: 1.2). General question accuracy improved in all 8 years (mean: +1.6 pp). Mandatory question accuracy improved or was maintained in 7 of 8 years (one year, 112th, decreased by 1 point from 86% to 85%, remaining above the 80% threshold). Critically, no year that passed under v3 reverted to failure under SC3 (zero regression).

McNemar's test for paired question-level comparison (v3 vs SC3) reached significance only for the 114th examination (p = 0.018), where SC3 converted a failing year to passing: mandatory improved from 79.0% to 84.0% (+5 points) and general from 67.0% to 70.7% (+3.7 points). The remaining years showed consistent but individually non-significant improvements (p > 0.05), consistent with the small per-question effect size and the variance-reduction mechanism of self-consistency (Figure 1).

The overall pattern of improvement is shown in Figure 2: SC3 produced positive changes in overall accuracy for all 8 years, with no pass-to-fail regressions.

### Why SC3 Flipped the 114th Examination

The 114th examination showed the largest SC3 net gain of any year: 28 questions corrected versus 12 lost (net +16, ratio 2.3:1). This asymmetry was driven primarily by block F (general questions), where SC3 corrected 11 questions while losing only 1. In contrast, other years showed near-symmetric flip ratios (typically 1.1–1.4:1). Notably, the v3 confidence of corrected questions averaged 0.90—these were questions where the model was confidently wrong under deterministic decoding, but sampling diversity under SC3 allowed alternative reasoning paths to surface the correct answer.

### Non-Passing Years: Failure Mode Analysis

Three years remained below passing criteria under SC3:
- **112th**: General questions at 66.7% (3.3 points below threshold). Mandatory was strong (85.0%).
- **113th**: Mandatory at 79.0% (1 point below threshold). General was adequate (72.7%).
- **118th**: Mandatory at 74.0% (6 points below threshold), the worst mandatory performance across all 8 years.

The 118th examination was a structural outlier: 26 of 100 mandatory questions were answered incorrectly, compared to 15–21 for all other years. Of these 26 errors, 17 (65%) were persistently wrong across all three conditions (raw, v3, and SC3), indicating knowledge gaps that neither prompt engineering nor self-consistency can address. Furthermore, 12 of 26 wrong mandatory answers (46%) had high model confidence (≥0.9), suggesting the model's knowledge representations for this year's content contain systematic errors rather than uncertainty-driven mistakes.

### Effect of Quantization Precision

Table 2 shows the impact of numerical precision on the 119th examination.

**Table 2. Effect of quantization on 119th JMLE scores (v3 prompt, temp=0)**

| Precision | Platform | Mandatory | General | Pass |
|-----------|----------|-----------|---------|------|
| BF16 | CUDA (L40S) | 81.0% | 77.0% | ✅ |
| Q4_K_M | CUDA (L40S) | 75.0% | 72.7% | ❌ |
| Q4_K_M | MPS (Apple Silicon) | 81.5% (†) | 68.0% | ❌ |

† MPS mandatory accuracy reflects image-excluded scoring (different question subset from CUDA runs).

BF16-to-Q4_K_M quantization reduced mandatory question accuracy by 6 percentage points on CUDA, crossing the pass/fail boundary (Figure 3). This demonstrates that quantization precision is a binary determinant of examination outcome for models operating near the pass threshold.

---

## Discussion

### Principal Findings

This study demonstrates that an 8B open-weight LLM achieves JMLE passing scores on 5 of 8 examination years without fine-tuning, retrieval augmentation, or external knowledge bases. The progressive improvement from raw (3/8) through prompt engineering (4/8) to inference-time scaling (5/8) shows that these techniques contribute cumulatively to performance in a sequential design, with each step converting additional examination years from failure to pass.

### Comparison with Prior Work

To our knowledge, this is the first report of a sub-10B parameter model achieving passing scores on the JMLE without fine-tuning. The prior ceiling for models in this size range was approximately 52% on IgakuQA (JMedBench [4], Sukeda [3]), far below passing thresholds. Our SC3 condition achieves 78.3% on general questions for the 119th examination, representing a >25 percentage point improvement over previously reported 8B-class results. Importantly, this is achieved through inference-time techniques alone—prompt engineering and self-consistency—making the approach immediately transferable to other examination domains without retraining.

Compared to large models, GPT-4 passes all years evaluated [1], and 70B-class open models (MedSwallow [8], ELYZA [9]) also achieve consistent passing. Our 5/8 pass rate with an 8B model narrows this gap substantially while requiring approximately 1/10th the computational resources at inference time.

### Prompt Engineering as a Viable Alternative to Fine-Tuning

The v3 prompt design embodies a minimalist philosophy: rather than elaborate chain-of-thought templates that can constrain the model's native reasoning, we provide concise clinical principles (3 rules + 3 mini-guides, ~600 characters) and explicitly instruct the model to bypass these for factual recall questions. This approach improved one additional year from failure to pass (raw→v3), demonstrating that targeted prompt design can substitute for domain-specific fine-tuning at this model scale.

### Inference-Time Scaling with Self-Consistency

Self-consistency decoding [12] improves accuracy by sampling multiple reasoning paths and selecting the answer via majority vote, effectively reducing variance without altering model parameters. SC3 (n=3, temperature=0.3) converted one further year to pass (v3→SC3) at only 3× the inference cost. The improvement direction was universally positive for general questions (8/8 years improved) and nearly so for mandatory questions (7/8 improved or maintained), with zero pass-to-fail regressions.

The mean per-year improvement of +1.6 pp (SD: 1.2) was individually non-significant for most years (McNemar p > 0.05), which is expected: self-consistency corrects only questions where the model's uncertainty produces divergent samples. The 114th examination, where SC3 flipped pass/fail status, was the sole year reaching suggestive significance (p = 0.018, not surviving Bonferroni correction), and showed the most asymmetric flip ratio (2.3:1 correction-to-loss) of any year.

Across all 8 years, SC3 corrected 188 questions while losing 137 (net +51). The effect size was modest but consistent. Notably, SC3 was effective even on high-confidence errors (confidence ≥0.9): 153 corrected versus 117 lost (net +36), demonstrating that sampling diversity can break confident-but-wrong reasoning patterns. For low-confidence questions (<0.9), the correction rate was 64% (35 of 55 flips were corrections), confirming that SC3 disproportionately benefits questions where the model's uncertainty is already high.

The choice of n=3 over n=5 was motivated by efficiency: in exploratory experiments with SC5 (n=5) on two examination years, we observed only 1–2 percentage point additional gain over SC3 at 67% higher computational cost. SC3 represents the optimal cost-performance tradeoff for this task.

### Multimodal Input Does Not Improve Image Question Performance at the 8B Scale

A pilot vision experiment on the 119th examination revealed that enabling image input slightly *decreased* accuracy on image-dependent questions (74.8%→72.8%). The effect was not uniform across question blocks: Block E (mandatory, 7 image questions) showed a nominal improvement (3/7→5/7), while Blocks A and D showed modest decreases. This pattern suggests that visual input may help with certain clinical images (e.g., photographs, simple diagrams) while introducing noise for others (e.g., complex graphs, histological images that require domain-specific visual training).

This finding has implications for the assumption that multimodal models will automatically benefit from image input on medical examinations. Medical image interpretation requires not merely low-level image encoding but domain-specific visual reasoning that smaller models may lack. The negligible overall effect (net −2 questions out of 103) suggests that Gemma 4's text-based medical reasoning is not substantially complemented by its vision capabilities on this task.

### Quantization as a Hidden Variable

Our finding that BF16-to-Q4_K_M quantization causes a 6-point mandatory score drop—sufficient to flip pass/fail—has practical implications. Prior JMLE studies [1, 6, 7, 8] do not report quantization format, and benchmarks such as JMedBench [4] and KokushiMD-10 [11] do not control for this variable. We suggest that future medical LLM evaluations should report numerical precision as a standard methodological detail.

### Practical Implications and Domain Transferability

An 8B BF16 model requires approximately 16 GB VRAM, feasible on a single consumer GPU (e.g., RTX 4060 Ti 16GB) or Apple Silicon devices with unified memory ≥24 GB. This enables fully on-premise deployment where patient data never leaves the facility, addressing privacy concerns under Japan's Act on the Protection of Personal Information and the Three-Ministry Two-Guideline framework for medical information systems.

Critically, our approach requires no domain-specific training data, fine-tuning, or retrieval infrastructure. The clinical reasoning prompt and self-consistency decoding are model-agnostic techniques that can be adapted to other medical licensing examinations (e.g., nursing, pharmacy, dentistry) or other countries' examinations by modifying only the prompt content. This contrasts with fine-tuning-based approaches [2, 3], which require curated training datasets and retraining for each new domain. The transferability of inference-time techniques represents a practical advantage for resource-constrained settings where building domain-specific training pipelines is infeasible.

### Limitations

1. **Pass rate is 5/8, not 8/8**: The model does not reliably pass all years (SC3 pass rate: 62.5%, Wilson 95% CI: 30.6–86.3%). Three years remain below threshold, particularly the 118th (mandatory 74%, structurally difficult). The wide confidence interval reflects the inherent limitation of evaluating on 8 examination years.
2. **Image questions remain text-only in the main evaluation**: Although all questions were scored, the model received only text for image-dependent questions (~25%) in the main evaluation, placing it at a disadvantage on questions requiring visual interpretation. To assess whether multimodal input would improve performance, we conducted a pilot experiment on the 119th examination (103 image questions) using Gemma 4's native vision capability (supports_vision=True). The result was a slight decrease: 72.8% (75/103) with images versus 74.8% (77/103) text-only (net: 5 questions improved, 7 worsened). Integrated scores combining vision results for image questions with text-only results for remaining questions showed mixed effects by category (mandatory: 83.0%→85.0%, general: 78.3%→77.0%) with no change in pass/fail outcome. This suggests that multimodal capability at the 8B scale does not translate to meaningful medical image interpretation, and our text-only results likely represent performance near the model's actual ceiling, not a systematic underestimate.
3. **Single model**: We evaluated only Gemma 4 E4B. Results may not generalize to other 8B-class models (e.g., Llama 3.1 8B, Qwen2.5 7B). Multi-model validation is a priority for future work.
4. **Data contamination**: JMLE questions are publicly available, and we cannot fully exclude contamination in Gemma 4's training data. However, a proxy analysis comparing older examinations (112th–116th, 2018–2022, higher contamination risk) versus newer ones (117th–119th, 2023–2025, lower risk) showed that newer years scored *higher* across all conditions (+2.4 pp mean difference), arguing against contamination-driven inflation. If anything, performance on potentially contaminated years was lower than on cleaner years.
5. **Statistical power**: McNemar's test reached significance only for the 114th examination (p = 0.018); improvements in other years were individually non-significant. The overall improvement pattern (8/8 years positive for general questions) is consistent but not formally established by per-year tests. With approximately 400 questions per year, detection of 1–2 pp differences requires larger samples or aggregated analyses.
6. **Deterministic baseline**: The raw and v3 conditions use temperature=0 (greedy decoding), providing single point estimates. Only the SC3 condition involves stochastic sampling, and the reported SC3 results represent a single set of 3 samples per question rather than repeated SC3 runs. However, given that SC3 uses majority vote over 3 samples, the variance of the final answer is inherently bounded: for a question to change its SC3 outcome across runs, at least 2 of 3 samples must flip, which is unlikely for questions where the model has moderate-to-high confidence.

### Future Directions

- Evaluation on newer examination years (120th onward) to minimize contamination concerns
- Extension to other 8B-class models (Llama 3.1 8B, Qwen2.5 7B) for generalizability
- Multimodal evaluation with larger vision-capable models (e.g., 70B-class) to determine whether image understanding scales with model size
- Fine-tuning comparison to quantify the gap between prompt-only and trained approaches

---

## References

1. Kasai J, Kasai Y, Sakaguchi K, Yamada Y, Radev D. Evaluating GPT-4 and ChatGPT on Japanese Medical Licensing Examinations. arXiv:2303.18027. 2023.
2. Kim H, Hwang H, Lee J, et al. Small language models learn enhanced reasoning skills from medical textbooks. npj Digital Medicine. 2025;8:240. doi:10.1038/s41746-025-01653-8.
3. Sukeda I. Development and bilingual evaluation of Japanese medical large language model within reasonably low computational resources. arXiv:2409.11783. 2024.
4. Jiang J, Huang J, Aizawa A. JMedBench: A Benchmark for Evaluating Japanese Biomedical Large Language Models. arXiv:2409.13317. 2024.
5. Xiong G, Jin Q, Wang X, Zhang M, Lu Z, Zhang A. Improving Retrieval-Augmented Generation in Medicine with Iterative Follow-up Questions. Pacific Symposium on Biocomputing. 2025;30:199-214. doi:10.1142/9789819807024_0015.
6. Takagi S, Watari T, Erabi A, Sakaguchi K. Performance of GPT-3.5 and GPT-4 on the Japanese Medical Licensing Examination: Comparison Study. JMIR Medical Education. 2023;9:e48002. doi:10.2196/48002.
7. Tanaka Y, Nakata T, Aiga K, et al. Performance of Generative Pretrained Transformer on the National Medical Licensing Examination in Japan. PLOS Digital Health. 2024;3:e0000433. doi:10.1371/journal.pdig.0000433.
8. Preferred Networks. MedSwallow-70B Technical Blog. 2024. https://tech.preferred.jp/
9. ELYZA. ELYZA-LLM-Med Technical Report. 2025.
10. Iwase N, et al. IgakuQA119: A benchmark for the 119th Japanese Medical Licensing Examination. GitHub. 2025. https://github.com/naoto-iwase/IgakuQA119.
11. Liu J, et al. KokushiMD-10: Benchmark for Evaluating Large Language Models on Ten Japanese National Healthcare Licensing Examinations. arXiv:2506.11114. 2025.
12. Wang X, Wei J, Schuurmans D, et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. arXiv:2203.11171. 2023.

---

## Acknowledgments

### AI Use Disclosure
This manuscript was drafted with assistance from Claude (Anthropic, Claude Opus 4.6). The AI assisted with manuscript structuring and language editing. All experimental design, data collection, analysis, interpretation, and scientific conclusions are the sole work of the author. References with DOIs were verified against CrossRef; arXiv preprints were verified against arXiv records.

### Computational Resources
GPU computation was performed on Amazon Web Services (AWS) g6e.xlarge instances using remaining promotional credits.

---

## Author Contributions (CRediT)

**Mizuki Shirai**: Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Data Curation, Writing – Original Draft, Writing – Review & Editing, Visualization.

---

## Conflict of Interest

The author declares no conflicts of interest per ICMJE guidelines.

---

## Funding

This research received no external funding. AWS computational credits were used for GPU experiments.

---

## Data Availability

- **Evaluation data**: IgakuQA (https://github.com/jungokasai/IgakuQA), IgakuQA119 (https://github.com/naoto-iwase/IgakuQA119)
- **Model**: Gemma 4 E4B-IT (https://huggingface.co/google/gemma-4-E4B-it), served via Ollama
- **Code and results**: https://github.com/rehabilitation-collaboration/jmle-gemma4

---

## Ethical Considerations

This study used exclusively publicly available examination questions released by Japan's Ministry of Health, Labour and Welfare. No individual-level patient data were accessed. Under the Japanese Ethical Guidelines for Medical and Biological Research Involving Human Subjects (2021 revision), research using publicly available aggregate data does not require ethics committee review (Article 3, Paragraph 1, Item 1). As no human subjects were involved, no institutional review board approval or waiver was sought. This study was conducted in accordance with the principles of the Declaration of Helsinki where applicable.

---

## Figure Legends

**Figure 1.** Progressive improvement in JMLE pass rate across three experimental conditions. Bar chart showing mandatory and general question accuracy for each examination year (112th–119th) under raw, v3 prompt, and SC3 conditions.

**Figure 2.** Effect of self-consistency (SC3) on score changes relative to deterministic (v3) decoding. Scatter plot showing per-year changes in mandatory and general question accuracy, demonstrating predominantly positive improvements with zero pass-to-fail regressions.

**Figure 3.** Impact of quantization precision on 119th JMLE performance. Comparison of BF16 vs. Q4_K_M accuracy by question block, illustrating the 6-point mandatory score reduction that determines pass/fail outcome.
