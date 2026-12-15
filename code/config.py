"""
Pilot configuration.

The pilot answers one question: is the Q8_0 -> Q4_K_M effect on OpenMP
generation measurable above sampling noise, and how many samples do we
need for the full run?

Keep this file as the single place experimental parameters live so the
methodology section can be written directly from it.
"""

from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
PROBLEMS = ROOT / "problems"

# ---------------------------------------------------------------------
# Models under test
# ---------------------------------------------------------------------
# Ollama tags. Pull these before running:
#   ollama pull qwen2.5-coder:7b-instruct-q8_0
#   ollama pull qwen2.5-coder:7b-instruct-q5_K_M
#   ollama pull qwen2.5-coder:7b-instruct-q4_K_M
#
# Verify exact tag names with `ollama list` -- naming varies by version.
# Three precision levels, ordered Q8_0 -> Q5_K_M -> Q4_K_M so the ordering
# in CONDITIONS matches the precision ordering. Sub-4-bit (Q2_K etc.)
# deliberately excluded: not in practical use for code generation -- a
# scoping decision for the paper's §3.3, not a gap.
CONDITIONS = [
    {"name": "q8_0",   "model": "qwen2.5-coder:7b-instruct-q8_0",   "label": "Q8_0 (baseline)"},
    {"name": "q5_k_m", "model": "qwen2.5-coder:7b-instruct-q5_K_M", "label": "Q5_K_M (mid)"},
    {"name": "q4_k_m", "model": "qwen2.5-coder:7b-instruct-q4_K_M", "label": "Q4_K_M (primary)"},
]

# ---------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------
SAMPLES_PER_PROBLEM = 10      # full pilot value (validated end to end at 2)
TEMPERATURE = 0.2             # low but non-zero: pass@1 needs some variance
TOP_P = 0.95
MAX_TOKENS = 1024             # raised from 400: 50/1200 completions (23 Q8_0,
                               # 18 Q5_K_M, 9 Q4_K_M) never closed their function
                               # brace at 400 and all failed to compile -- a
                               # confound that penalized the baseline hardest
                               # and biased against the study's hypothesis
SEED_BASE = 1000              # sample i uses SEED_BASE + i, for reproducibility

# ---------------------------------------------------------------------
# Problem selection
# ---------------------------------------------------------------------
# Full pilot scale: 20 problems x 10 samples x 2 modalities x 2 conditions
# = 800 generations. Validated end to end at N_PROBLEMS=5, SAMPLES_PER_PROBLEM=2
# first (raw ParEval driver wiring, stratified sampling, instruct-formatted
# prompting, problem-level statistics -- see lab notes / git history on this file).
N_PROBLEMS = 20               # matched pairs, so 40 prompts per condition
MODALITIES = ["serial", "omp"]

# Stratified sampling: ParEval's 60 problems span 12 problem types
# (dense_la, fft, geometry, graph, histogram, reduce, scan, search, sort,
# sparse_la, stencil, transform). Taking the first N_PROBLEMS alphabetically
# picks all-dense_la for N_PROBLEMS<=5 -- one category, and an unusually hard
# one (true loop-carried dependencies in LU decomp/solve/gemm). problems.py
# round-robins across categories (in an order shuffled by this seed) instead.
# Recorded here rather than inline so it's citable in §3.4 and reproducible.
PAREVAL_SEED = 42

# Point this at your ParEval clone to use the real benchmark.
# Leave as None to run against the bundled smoke-test problems first.
# WSL path -- this harness runs under WSL (see README's toolchain notes).
PAREVAL_PATH = Path("/home/rscheng/ParEval")

# ---------------------------------------------------------------------
# Compilation and execution
# ---------------------------------------------------------------------
CXX = "g++"
CXX_FLAGS_SERIAL = ["-O2", "-std=c++17"]
CXX_FLAGS_OMP = ["-O2", "-std=c++17", "-fopenmp"]
# ParEval's real drivers compile/run much more than the smoke test's single
# main(): bigger problem sizes (up to 1<<24 elements) and, for the primary
# (non-TSan) run, omp-driver.cc's fixed 5+5 timing iterations. Bumped from
# the smoke-test defaults (30s/15s) accordingly.
COMPILE_TIMEOUT = 60          # seconds
RUN_TIMEOUT = 60              # seconds
OMP_NUM_THREADS = 4           # fixed so results are comparable across runs

# ---------------------------------------------------------------------
# Ollama endpoint
# ---------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
REQUEST_TIMEOUT = 300

# ---------------------------------------------------------------------
# Decision thresholds (from the pilot design)
# ---------------------------------------------------------------------
# Grade at or above which analyse.py counts a sample as "correct" for pass@1.
# 4 = race_free only. 3 = passed the unit test regardless of TSan verdict.
#
# Set to 3 for now: GCC+TSan false-positives on integer OpenMP reductions
# (confirmed by hand: a correct `reduction(+:int)` is flagged racy, a correct
# `reduction(+:double)` is not -- see lab notes) mean the race detector isn't
# trustworthy yet. evaluate.py still records the full grade every run, so
# flipping this to 4 later costs one config change and an analyse.py rerun,
# no regeneration needed.
PASS_THRESHOLD = 3

# If baseline OpenMP pass@1 falls below this, pass@1 lacks headroom and we
# switch to the graded metric (compiles -> race-free -> correct).
FLOOR_THRESHOLD = 0.15

# Gap change below this is unlikely to be defensible at n=60 without
# substantially more samples per problem.
MIN_INTERESTING_DELTA = 0.05
