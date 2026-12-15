# Supplementary materials: Precision-Sensitivity of the Parallelism Gap

[![DOI](https://zenodo.org/badge/github/1497282266.svg)](https://doi.org/10.5281/zenodo.25222808)

Code, prompts and data for the ICMLSC 2027 paper:

> A. L. Alix, R. S. Cheng, J. A. Sabonsolin, J. H. J. C. Ortega.
> *Precision-Sensitivity of the Parallelism Gap: Post-Training Quantization and
> OpenMP Code Generation in Small Language Models.* ICMLSC 2027, Tokyo,
> Springer CCIS (paper M5724).

Repository: https://github.com/rscheng0707/precision-parallelism-gap

The study evaluates Qwen2.5-Coder-7B-Instruct at three GGUF quantization levels
(Q8_0, Q5_K_M, Q4_K_M) on twenty stratified ParEval problems in matched serial
and OpenMP variants: 3 conditions × 20 problems × 2 modalities × 10 samples =
**1,200 completions**, each compiled and validated against ParEval's own drivers.

## Contents

| Path | What it is |
|---|---|
| `code/config.py` | Every experimental parameter (models, sampling, seeds, thresholds). |
| `code/problems.py` | Loads ParEval and performs the stratified 20-problem selection (`PAREVAL_SEED = 42`). |
| `code/generate.py` | Calls Ollama; one JSONL row per completion; resumable. Contains the exact prompt wrapper. |
| `code/evaluate.py` | Compile → run → ThreadSanitizer; assigns the 0–4 graded outcome. |
| `code/analyse.py` | pass@1, parallelism gap, Page's L, Wilcoxon, self-consistency, divergence, minimum detectable effect. |
| `code/tsan_driver.cc` | Minimal driver used to reproduce the ThreadSanitizer false positive on integer reductions (paper Sect. 3.6). |
| `code/HARNESS-README.md` | The harness's original working README (pilot-era; see note below). |
| `notes/` | The working notes the paper's Sections 3–6 were written from. |
| `data/` | Generations and evaluation records (see `data/README.md`). |

## The prompt (paper Sect. 3.4)

ParEval prompts are completion-style, ending at an open brace. Each was sent
through the model's instruct path wrapped as follows (`generate.py`,
`_pareval_prompt`), where `{kind}` is `OpenMP-parallelised` or `sequential`
and `{prompt}` is the unmodified ParEval prompt:

```
Complete the following {kind} C++ function.
Respond with ONLY the code that continues directly from the final open brace shown below -- the remaining function body. Do not repeat the signature, comments, or includes already shown, and do not write a main function or anything else. Put the continuation in a single ```cpp code block and nothing else.

{prompt}
```

Sampling: temperature 0.2, top-p 0.95, max 1,024 tokens, seed 1000 + i for
sample i (identical across conditions, which is what makes the matched-seed
divergence measure meaningful).

## Reproducing

Environment used: Windows 11 + WSL2 (Ubuntu), g++ 15.2.0 (`-O2 -std=c++17
-fopenmp`, `OMP_NUM_THREADS=4`), Ollama 0.32.6, NVIDIA RTX 5070 Laptop GPU
(8 GB). WSL2 was needed because no Windows toolchain supports ThreadSanitizer.

1. Clone ParEval (Nichols et al., HPDC 2024) and set `PAREVAL_PATH` in
   `code/config.py`. ParEval itself is not redistributed here.
2. Pull the three models:
   `ollama pull qwen2.5-coder:7b-instruct-q8_0` (and `-q5_K_M`, `-q4_K_M`).
3. From `code/`: `python3 generate.py`, then `python3 evaluate.py`, then
   `python3 analyse.py`.

To re-run only the analysis on the archived data (no GPU, Ollama or ParEval
needed; Python 3 with SciPy is enough), copy `data/results/` to
`code/results/` and run `python3 analyse.py`. On the archived data this
reproduces every value reported in the paper's Tables 1–4 and Sections 4–5
(checked 15 December 2026 with SciPy 1.18.1).

Because generation runs on a GPU through Ollama, regenerated completions may
not be byte-identical to the archived ones even with the same seeds; the
archived data is the record the paper's numbers come from.

## Notes for readers

- **Headline pass@1 uses grade ≥ 3** (`PASS_THRESHOLD = 3`), because GCC's
  ThreadSanitizer misreports correct integer OpenMP reductions as races
  (paper Sect. 3.6). The full grade is recorded for every completion.
- **Stale comment in `config.py`:** lines 54–55 describe an earlier
  two-condition pilot ("800 generations"). The archived run used the three
  conditions listed in `CONDITIONS`, giving 1,200. The code is archived as it
  was run, so the comment is left unchanged.
- `HARNESS-README.md` likewise describes the pilot stage (GO/ADJUST/PIVOT
  verdicts, two models). The paper reports the full three-condition run.

## Licence

Code (`code/`): MIT. Data and notes (`data/`, `notes/`): CC BY 4.0. See `LICENSE`.

## Citation

Cite the paper above together with this archive:

> A. L. Alix, R. S. Cheng, J. A. Sabonsolin, J. H. J. C. Ortega.
> Supplementary materials for "Precision-Sensitivity of the Parallelism Gap".
> Zenodo (2026). https://doi.org/10.5281/zenodo.25222808

Machine-readable metadata is in `CITATION.cff`.
