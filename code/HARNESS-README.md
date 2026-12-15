# Pilot Harness

Answers one question before you commit to the full experiment:

> Is the Q8_0 → Q4_K_M effect on OpenMP generation measurable above sampling noise,
> and how many samples does the full run need?

## Setup

```bash
# 1. Pull the models (check exact tags with `ollama list`)
ollama pull qwen2.5-coder:7b-instruct-q8_0
ollama pull qwen2.5-coder:7b-instruct-q4_K_M

# 2. Confirm the toolchain
g++ --version          # needs -fopenmp and -fsanitize=thread
python3 -c "import scipy"   # pip install scipy if missing

# 3. Smoke test the pipeline with the bundled problems (5 pairs)
python3 generate.py
python3 evaluate.py
python3 analyse.py
```

If that produces a results table, the pipeline works. Then point at the real benchmark:

```python
# config.py
PAREVAL_PATH = Path("/path/to/your/ParEval")
N_PROBLEMS = 20
```

and rerun. Generation is cached in `results/*.jsonl`, so reruns skip completed work
and an interrupted run costs nothing.

## What each file does

| File | Role |
|---|---|
| `config.py` | Every experimental parameter. Write §3 of the paper from this file. |
| `problems.py` | Loads ParEval, or bundled smoke-test pairs. Pairing key is `pid`. |
| `generate.py` | Ollama calls, resumable, one JSONL row per completion. |
| `evaluate.py` | Compile → run → ThreadSanitizer. Produces a graded outcome. |
| `analyse.py` | pass@1 with Wilson CIs, parallelism gap, paired test, GO/ADJUST/PIVOT. |

## The grading scale, and why it matters

```
0  compile_fail
1  compiles      built but crashed
2  runs          executed, wrong answer
3  correct_racy  passed the tests, but ThreadSanitizer found a race
4  race_free     passed and clean
```

Grade 3 is the important one. A missing `reduction` clause produces code that
passes unit tests **intermittently** — it is wrong, but the test only catches it
when the thread interleaving happens to be unlucky. We verified this directly:
a racy sum passed its unit test on the first run and was caught immediately by
ThreadSanitizer.

This means **pass@1 measured by unit test alone systematically undercounts exactly
the parallel-semantic errors this study is about.** Recording the graded scale from
the start means that if pass@1 turns out to lack headroom, you already have the
finer measure and do not need to regenerate anything.

## Reading the decision

`analyse.py` ends with one of three verdicts, applied against thresholds in `config.py`:

- **GO** — adequate headroom, effect above threshold. Scale to the full design.
- **ADJUST** — effect present but possibly underpowered. Raise `SAMPLES_PER_PROBLEM`
  and add Q2_K to test for a monotonic trend across four levels.
- **PIVOT METRIC** — baseline OpenMP pass@1 below the floor. Switch the primary
  metric to the graded scale and rerun the analysis.

## Practical notes

- **ThreadSanitizer is slow**, roughly 5–15× runtime. It only runs on OpenMP
  completions that already passed, so the cost is bounded. If the pilot drags,
  raise `RUN_TIMEOUT` rather than disabling it.
- **`OMP_NUM_THREADS` is fixed at 4** so results are comparable across runs. On
  your Ryzen 9 you could raise it, but then note the value in §3.4.
- **Set `temperature > 0`.** At temperature 0 every sample is identical and
  pass@1 has no variance to estimate.
- **Verify Ollama tag names.** Quantization suffixes vary between Ollama versions
  and `q4_K_M` capitalisation is inconsistent across model repositories.

## After the pilot

The numbers feed directly into the paper's §3 placeholders: sample count into
§3.4, model identifiers into §3.3, and the power estimate into §3.6.
