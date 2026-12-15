# §3 Methods — lab notes

Pilot run, 2026-08-07/08. Everything below is recorded from the harness as run,
not reconstructed. Parameter values live in `config.py`; this file is the prose
version plus the decisions and pitfalls that the config alone doesn't explain.

---

## 3.1 Models and quantization levels

Single base model, three quantization levels, all pulled from the Ollama registry:

| Condition | Ollama tag | On-disk size |
|---|---|---|
| Q8_0 (baseline) | `qwen2.5-coder:7b-instruct-q8_0` | 8.1 GB |
| Q5_K_M (mid) | `qwen2.5-coder:7b-instruct-q5_K_M` | 5.4 GB |
| Q4_K_M (primary) | `qwen2.5-coder:7b-instruct-q4_K_M` | 4.7 GB |

Tags verified against `ollama list` after pulling; Ollama's capitalisation of
quantization suffixes is inconsistent across versions, and the canonical form
on this install is lowercase `q` with uppercase `K_M`.

**Scoping decision — sub-4-bit excluded.** Q2_K and other sub-4-bit
quantizations are not in practical use for code generation, so the design
covers the range practitioners actually deploy (8→5→4 bit) rather than
extending to a level whose degradation is uncontroversial and irrelevant to
deployment. This is a scoping choice, not a coverage gap.

Ordering in `config.CONDITIONS` is Q8_0 → Q5_K_M → Q4_K_M so that list order
is precision order; the analysis relies on this for the trend test.

## 3.2 Benchmark and problem selection

ParEval (Parallel Software and Systems Group, University of Maryland),
`develop` branch, commit `9e2a9afafa2c9686fdd3310defde0f9a8c3731c1`
(2025-11-04). ParEval ships 420 prompts = 60 problems × 7 execution models
across 12 problem types. Only `serial` and `omp` were loaded; the other five
(mpi, mpi+omp, cuda, kokkos, hip) were skipped.

**Stratified sampling.** 20 of the 60 problems were selected by round-robin
across problem types, with both the category visiting order and the
within-category order shuffled under a fixed seed (`PAREVAL_SEED = 42`).

This replaced naive alphabetical selection, which was found to be badly
skewed: the first 5 problems alphabetically are all `dense_la`, one category
of twelve, and an atypically hard one (LU decomposition, triangular solve,
and GEMM all carry true loop-carried dependencies). An early validation run
on that unstratified set produced 0% OpenMP pass@1 and would have been
misread as a model-capability result rather than a sampling artifact.

The 20 selected problems cover all 12 categories (8 categories appear twice,
4 once). Full list in §4 Table A1.

`serial` and `omp` variants of a problem share ParEval's `name` field, which
is the pairing key for all paired statistics.

## 3.3 Prompting and generation

| Parameter | Value | Note |
|---|---|---|
| `TEMPERATURE` | 0.2 | matches ParEval's own default |
| `TOP_P` | 0.95 | matches ParEval's own default |
| `MAX_TOKENS` | 1024 | raised from an initial 400; see §3.9 |
| `SAMPLES_PER_PROBLEM` | 10 | sample *i* uses seed `SEED_BASE + i` |
| `SEED_BASE` | 1000 | identical seeds across conditions |

Temperature and top-p were checked directly against ParEval's
`generate/generate.py` (both default to 0.2 / 0.95) rather than assumed, so
sampling is comparable to published ParEval numbers. Low temperature is also
the right choice on its own terms for pass@1, where optimal sampling
temperature rises with *k*.

Seeds are held identical across conditions, so any sample index *i* is
directly comparable between Q8_0, Q5_K_M and Q4_K_M. This is what makes the
cross-model divergence metric (§4) meaningful.

**Instruct-formatted prompting.** ParEval's prompts are completion-style —
they end mid-function at an open brace. Prompts are wrapped in an explicit
instruction asking for only the continuation, and the model is called through
Ollama's normal instruct/chat path. Completions are extracted from the
returned markdown code block.

An earlier iteration used Ollama's `raw: true` mode to bypass the chat
template. That was reverted deliberately, for two reasons:

1. Instruction-following degradation under quantization is part of what this
   study measures. Raw completion bypasses the model's instruct-tuned
   behaviour entirely, so a real quantization effect on instruction-following
   would be invisible to the design.
2. Raw mode produced degenerate non-answers unrelated to model capability. The
   serial AXPY problem — a one-line function — returned a bare
   `// TODO: implement this function.` stub under raw mode, for both models,
   on every sample, while the OpenMP variant of the same problem did not.
   That single artifact was solely responsible for an apparent (and spurious)
   OpenMP-beats-serial inversion in an early run.

## 3.4 Execution environment and toolchain

| Component | Version |
|---|---|
| OS | Windows 11 + WSL2, kernel 6.18.33.2-microsoft-standard-WSL2 |
| Distro | Ubuntu |
| Compiler | g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 |
| Ollama | 0.32.6 |
| Python | 3.14.4 |
| scipy / numpy | 1.18.0 / 2.5.1 |
| GPU | NVIDIA RTX 5070 Laptop, 8 GB VRAM |

Generation ran against a local Ollama server with `OLLAMA_KEEP_ALIVE=-1` so
models stay resident between calls. Q8_0 does not fit entirely in 8 GB VRAM
(`ollama ps` reported a 28%/72% CPU/GPU split at 8.5 GB resident); Q5_K_M and
Q4_K_M fit. This affects wall-clock time only, not outputs.

Compilation and execution parameters:

| Parameter | Value |
|---|---|
| `CXX_FLAGS_SERIAL` | `-O2 -std=c++17` |
| `CXX_FLAGS_OMP` | `-O2 -std=c++17 -fopenmp` |
| `OMP_NUM_THREADS` | 4 (fixed, for cross-run comparability) |
| `COMPILE_TIMEOUT` | 60 s |
| `RUN_TIMEOUT` | 60 s |

WSL2 was required rather than native Windows: MinGW-w64 GCC does not support
`-fsanitize=thread`, so race detection is unavailable on native Windows
toolchains entirely.

## 3.5 Evaluation and the graded scale

Generated code is evaluated against **ParEval's own drivers**, not
hand-written tests. Each completion is written to `generated-code.hpp`,
compiled together with the problem's `drivers/cpp/benchmarks/<type>/<name>/cpu.cc`
and the execution-model driver `drivers/cpp/models/{serial,omp}-driver.cc`,
with `-DUSE_{SERIAL,OMP}` and the problem's `DRIVER_PROBLEM_SIZE` from
ParEval's `problem-sizes.json`. Correctness is ParEval's `validate()` against
its own reference implementation. `NO_INLINE` is inserted into the prompt
signature, mirroring ParEval's `patch_prompt()`.

Outcomes are recorded on a 5-point graded scale rather than binary pass/fail:

| Grade | Name | Meaning |
|---|---|---|
| 0 | `compile_fail` | did not build |
| 1 | `compiles` | built, but crashed or produced no verdict |
| 2 | `runs` | executed, failed ParEval validation |
| 3 | `correct_racy` | passed validation, ThreadSanitizer flagged a race |
| 4 | `race_free` | passed validation, no race detected |

`PASS_THRESHOLD = 3` for the headline pass@1 — i.e. grade 3 counts as a pass.
This is a deliberate consequence of §3.6: race detection is not currently
trustworthy, so folding it into the primary metric would import a known
instrument error. The full grade is recorded on every sample regardless, so
raising the threshold to 4 later costs one config change and an `analyse.py`
rerun, with no regeneration.

**Completion post-processing.** Completions are truncated at the point brace
depth returns to zero. Models frequently continue past the target function
into a demonstration `main()`, which collides with the driver's `main()` at
link time. This is a mechanical fix for a prompt-compliance failure, not a
correctness rescue — a completion whose braces never balance is left as-is
and fails to compile (see limitation below).

## 3.6 Race detection is not reliable on stock toolchains

**Finding, reproduced by hand and not inferred:** GCC + ThreadSanitizer
systematically misreports *correct* integer OpenMP reductions as data races.

A hand-written, indisputably correct `#pragma omp parallel for reduction(+:count)`
over an `int` is flagged by TSan under g++ 15.2.0. The same pattern reducing
over a `double` is not. The mechanism is that libgomp's internal reduction
combine step is not TSan-annotated; for integer reductions the combine uses a
plain atomic write that TSan cannot link by happens-before to the final read,
whereas the floating-point path takes a lock-based route TSan does recognise.

This is not a nuisance detail. It means the grade 3 / grade 4 boundary — the
distinction this study most wants to measure — is polluted by compiler-runtime
noise for an entire class of correct programs, and any race-aware evaluation
of generated OpenMP using the default Linux toolchain inherits that bias.

Two remedies were tried and rejected:

- **Clang + `libomp`.** Installed clang 21.1.8 and `libomp-dev`. TSan still
  reports races on a trivially correct `reduction(+:s)`, twice, inside
  `libomp.so`'s barrier machinery. LLVM's OpenMP runtime only carries the
  necessary annotations when built with `-DLIBOMP_TSAN_SUPPORT=ON`; Ubuntu's
  stock package is not. The tool designed for this (Archer) requires that
  custom runtime build.
- **`TSAN_OPTIONS=ignore_noninstrumented_modules=1`.** Validated in both
  directions, as any suppression must be. The known-racy case (no reduction
  clause) was still caught — but the known-correct case was *also* still
  flagged, so the flag does not fix the false positive. Abandoned.

A blanket `race:libgomp.so` suppression was considered and rejected on
principle: a missing `reduction` clause *is* a race inside the OpenMP
runtime's memory, so suppressing all libgomp-attributed races would suppress
the exact failure mode the study exists to count — trading false positives for
false negatives on the dependent variable.

Consequence for this pilot: race detection is reported but not used in the
primary metric (`PASS_THRESHOLD = 3`). Resolving it requires building LLVM's
OpenMP runtime with TSan support and adopting Archer. Deferred.

## 3.7 Statistical analysis

**Unit of analysis is the problem, not the sample.** At temperature 0.2 a
large fraction of samples within a problem come back byte-identical
(§4 reports effective vs nominal *n*). Repeated samples of one problem are
therefore not independent draws, and a Wilson interval over pooled samples has
a real effective *n* smaller than its nominal *n*, producing overconfident
intervals. Each problem's samples are collapsed to one per-problem rate first;
confidence intervals are then computed across problems, which is the true unit
of random variation (which task did we happen to draw). Point estimates are
unchanged by this — every problem has the same sample count — only intervals
differ.

**Primary test: Page's L trend test**, on per-problem OpenMP pass rates,
ordered Q4_K_M < Q5_K_M < Q8_0 by predicted mean. Page's L rather than
Jonckheere–Terpstra: JT assumes independent samples per group, but this is a
repeated-measures design — the same 20 problems measured at all three
precision levels — so JT would discard the problem pairing and lose power.
Page's L is the trend test for exactly this randomized-block structure.

**Secondary:** pairwise Wilcoxon signed-rank (Q8_0 vs Q4_K_M) on both pass@1
and mean grade, retained so the two designs' sensitivity can be compared at
the observed effect size.

**Minimum detectable effect** is reported for both designs at n=60 (ParEval's
full OpenMP set), so the study states a bound rather than an absence. The
pairwise MDE inverts the same n = ⌈(2.8/d)²⌉ heuristic used for the power
estimate. The trend MDE is estimated by Monte Carlo directly against
`scipy.stats.page_trend_test`, calibrated on this pilot's observed
between-problem and residual variance, because no closed-form power formula
for Page's L was considered reliable enough to derive analytically here.

## 3.8 Two prompting pitfalls worth reporting

Both were found by hand during pipeline validation and both silently produce
data that looks like a model-quality result:

1. **Ollama applies the instruct chat template to completion-style prompts by
   default.** A ParEval prompt sent without `raw: true` returns a
   conversational answer ("Certainly! LU factorization is…") that re-declares
   includes and the full function signature. Concatenated with ParEval's
   driver as the harness intends, this duplicates declarations and fails to
   compile — producing 100% compile failure across both models, which reads as
   catastrophic model incapability rather than a harness bug.
2. **Raw completion has no stop token**, so models run past the target
   function into a demonstration `main()` that collides with the driver's
   `main()` at link time.

The resolution adopted here (instruct-formatted prompts, brace-depth
truncation as a safety net) makes non-compliance a *recorded outcome* rather
than a silent artifact: a model that ignores the instruction now scores grade 0
for a real reason.

## 3.9 Limitations

- **`MAX_TOKENS` was originally set to 400 and this was a real confound, not
  a footnote.** At 400, 50 of 1200 completions (4.2%) never closed the
  function brace and all 50 failed to compile — 100%, in every condition —
  and the incidence was skewed against the hypothesis: Q8_0 23/400, Q5_K_M
  18/400, Q4_K_M 9/400. The baseline was penalised hardest, biasing the
  headline numbers *against* finding degradation. **This was corrected**: all
  three conditions were regenerated from scratch at `MAX_TOKENS=1024`, same
  20 problems, same seed, same everything else. Truncation dropped to 14/1200
  (6/5/3), and all numbers in §4 are from this corrected run. The original
  400-token data is preserved in `results_maxtok400/` and the comparison is
  reported in §4 Table 8 for the record, but is superseded, not primary.
- **20 of 60 problems, 10 samples each.** Pilot scale by design.
- **Race detection unresolved** (§3.6); grade 3/4 boundary not trustworthy.
- **Single base model, single family.** No claim about other architectures or
  parameter counts.
- **Low informative-*n*.** 11 of 20 OpenMP problems have identical mean grade
  across all three precisions, and 15 of 20 have identical pass@1. The effective
  number of problems carrying trend information is roughly 5–9, not 20. This
  is the dominant power constraint and is discussed in §4/§6.
