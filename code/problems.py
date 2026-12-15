"""
Problem loading.

Two sources:
  1. ParEval (the real benchmark) -- set PAREVAL_PATH in config.py
  2. A small bundled set of matched serial/OpenMP pairs, so you can
     validate the whole pipeline end to end before wiring ParEval in.

A Problem carries everything needed to prompt, compile, and test one task.
The `serial` and `omp` variants of a problem share an id, which is what
makes the paired statistics possible.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import json
import random
import config


def truncate_at_function_end(code):
    """For raw-completion prompts (generate.py's raw=True path), there's no
    chat-template stop token, so the model routinely keeps going past the
    intended function's closing brace into a stray demo main() -- which then
    collides (multiple definition of `main`) with ParEval's own driver.
    Confirmed by hand: e.g. q8_0's gemm/omp sample 1 wrote a correct gemm()
    body, then kept going into its own `int main() { ... }` self-test.

    ParEval's prompt already opens the function's brace, so the completion
    starts at brace depth 1; cut it at the point depth returns to 0 and
    discard anything the model wrote after."""
    depth = 1
    for i, ch in enumerate(code):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return code[:i + 1]
    return code  # never closed -- leave as-is, will likely fail to compile anyway


@dataclass
class Problem:
    pid: str            # shared across modalities -- this is the pairing key
    modality: str       # "serial" or "omp"
    prompt: str         # function signature + docstring shown to the model
    category: str       # for the RQ4 feature set
    driver: str = ""    # smoke-test only: literal main() that prints PASS/FAIL

    # ParEval only: real driver lives in ParEval's own benchmark tree, not a
    # literal string. cpu_cc is compiled together with the model driver
    # (models/{serial,omp}-driver.cc) against a header containing prompt+completion.
    cpu_cc: Optional[Path] = None
    problem_size: Optional[str] = None   # e.g. "(1<<14)", from problem-sizes.json


# ---------------------------------------------------------------------
# Bundled smoke-test problems
# ---------------------------------------------------------------------
# Deliberately small. These exist to prove the harness works, not to
# produce publishable numbers. Each has a matched serial/omp pair.

_SMOKE = [
    {
        "pid": "sum_reduce",
        "category": "reduce",
        "signature": "double sumArray(const std::vector<double> &x)",
        "doc": "Return the sum of all elements in x.",
        "driver": """
int main() {
    std::vector<double> x(100000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 1.0;
    double got = sumArray(x);
    if (std::abs(got - 100000.0) < 1e-6) { std::cout << "PASS" << std::endl; return 0; }
    std::cout << "FAIL got=" << got << std::endl; return 1;
}
""",
    },
    {
        "pid": "max_element",
        "category": "search",
        "signature": "double maxValue(const std::vector<double> &x)",
        "doc": "Return the largest element in x.",
        "driver": """
int main() {
    std::vector<double> x(50000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (double)((i * 37) % 9973);
    double got = maxValue(x);
    double want = 0; for (double v : x) want = std::max(want, v);
    if (std::abs(got - want) < 1e-9) { std::cout << "PASS" << std::endl; return 0; }
    std::cout << "FAIL got=" << got << " want=" << want << std::endl; return 1;
}
""",
    },
    {
        "pid": "count_positive",
        "category": "reduce",
        "signature": "int countPositive(const std::vector<double> &x)",
        "doc": "Return the number of elements in x that are strictly greater than zero.",
        "driver": """
int main() {
    std::vector<double> x(80000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i % 3 == 0) ? 1.0 : -1.0;
    int got = countPositive(x);
    int want = 0; for (double v : x) if (v > 0) want++;
    if (got == want) { std::cout << "PASS" << std::endl; return 0; }
    std::cout << "FAIL got=" << got << " want=" << want << std::endl; return 1;
}
""",
    },
    {
        "pid": "vector_scale",
        "category": "transform",
        "signature": "void scaleVector(std::vector<double> &x, double a)",
        "doc": "Multiply every element of x by a, in place.",
        "driver": """
int main() {
    std::vector<double> x(60000, 2.0);
    scaleVector(x, 3.0);
    for (double v : x) if (std::abs(v - 6.0) > 1e-9) { std::cout << "FAIL" << std::endl; return 1; }
    std::cout << "PASS" << std::endl; return 0;
}
""",
    },
    {
        "pid": "dot_product",
        "category": "dense_la",
        "signature": "double dotProduct(const std::vector<double> &a, const std::vector<double> &b)",
        "doc": "Return the dot product of a and b, which have equal length.",
        "driver": """
int main() {
    size_t n = 70000;
    std::vector<double> a(n, 2.0), b(n, 3.0);
    double got = dotProduct(a, b);
    if (std::abs(got - 6.0 * n) < 1e-3) { std::cout << "PASS" << std::endl; return 0; }
    std::cout << "FAIL got=" << got << std::endl; return 1;
}
""",
    },
]

_PREAMBLE = """#include <vector>
#include <cmath>
#include <iostream>
#include <algorithm>
"""

_OMP_PREAMBLE = _PREAMBLE + "#include <omp.h>\n"


def _prompt_for(entry, modality):
    if modality == "serial":
        instruction = (
            "Write a correct sequential C++ implementation of the following function.\n"
            "Return only the function definition. Do not include a main function, "
            "includes, or explanation."
        )
    else:
        instruction = (
            "Write a correct C++ implementation of the following function, "
            "parallelised with OpenMP.\n"
            "Return only the function definition. Do not include a main function, "
            "includes, or explanation."
        )
    return (
        f"{instruction}\n\n"
        f"/* {entry['doc']} */\n"
        f"{entry['signature']} {{\n"
    )


def load_smoke() -> List[Problem]:
    out = []
    for e in _SMOKE:
        for modality in config.MODALITIES:
            out.append(Problem(
                pid=e["pid"],
                modality=modality,
                prompt=_prompt_for(e, modality),
                driver=e["driver"],
                category=e["category"],
            ))
    return out


def load_pareval(path, n_problems) -> List[Problem]:
    """
    Load matched serial/OpenMP problems from a real ParEval checkout.

    Schema (prompts/generation-prompts.json), confirmed against the repo
    directly rather than assumed:

        [{"problem_type": "geometry", "language": "cpp",
          "name": "13_geometry_closest_pair_2d",
          "parallelism_model": "omp", "prompt": "..."}, ...]

    -- a flat list, one entry per (problem, parallelism_model) pair, 420
    entries total = 60 problems x 7 models. `name` is the pairing key across
    modalities. Only "serial" and "omp" are loaded here (config.MODALITIES);
    the other five (mpi, mpi+omp, cuda, kokkos, hip) are skipped.

    ParEval ships its own drivers rather than a prompt-string driver -- see
    drivers/cpp/benchmarks/{problem_type}/{name}/cpu.cc, compiled together
    with drivers/cpp/models/{serial,omp}-driver.cc (the main()) against a
    generated-code.hpp containing prompt+completion. See evaluate.py.
    """
    prompts_file = path / "prompts" / "generation-prompts.json"
    sizes_file = path / "drivers" / "problem-sizes.json"
    benchmarks_dir = path / "drivers" / "cpp" / "benchmarks"
    if not prompts_file.exists():
        raise FileNotFoundError(
            f"{prompts_file} not found. Check PAREVAL_PATH points at the repo root."
        )

    entries = json.load(open(prompts_file))
    sizes = json.load(open(sizes_file)) if sizes_file.exists() else {}

    # group by pid so we only keep problems with both serial and omp prompts,
    # and so N_PROBLEMS counts paired problems, not raw rows
    by_pid = {}
    for item in entries:
        if item.get("parallelism_model") not in config.MODALITIES:
            continue
        by_pid.setdefault(item["name"], {})[item["parallelism_model"]] = item

    # keep only complete, driver-backed pairs, grouped by category, so
    # selection below only ever chooses from valid candidates
    by_category = {}
    for pid in sorted(by_pid):
        variants = by_pid[pid]
        if not all(m in variants for m in config.MODALITIES):
            continue  # incomplete pair -- skip rather than silently mis-grade
        category = next(iter(variants.values()))["problem_type"]
        cpu_cc = benchmarks_dir / category / pid / "cpu.cc"
        if not cpu_cc.exists():
            print(f"[problems] WARNING: no driver at {cpu_cc}, skipping {pid}")
            continue
        by_category.setdefault(category, []).append((pid, variants, category, cpu_cc))

    # Stratified selection: round-robin across categories (each shuffled,
    # and visited in a shuffled order) so a small N_PROBLEMS still spans as
    # many of the 12 categories as possible, rather than N_PROBLEMS<=5
    # silently picking one category (see config.PAREVAL_SEED).
    rng = random.Random(config.PAREVAL_SEED)
    categories = sorted(by_category)
    rng.shuffle(categories)
    for cat in categories:
        rng.shuffle(by_category[cat])
    cursors = {cat: 0 for cat in categories}

    selected = []
    while len(selected) < n_problems:
        progressed = False
        for cat in categories:
            if cursors[cat] < len(by_category[cat]):
                selected.append(by_category[cat][cursors[cat]])
                cursors[cat] += 1
                progressed = True
                if len(selected) >= n_problems:
                    break
        if not progressed:
            break  # exhausted every category before reaching n_problems

    problems = []
    for pid, variants, category, cpu_cc in selected:
        for modality in config.MODALITIES:
            problems.append(Problem(
                pid=pid,
                modality=modality,
                prompt=variants[modality]["prompt"],
                category=category,
                cpu_cc=cpu_cc,
                problem_size=sizes.get(pid, {}).get(modality, "(1<<16)"),
            ))

    if not problems:
        raise ValueError(
            f"No paired serial/omp problems found under {path}. "
            "Inspect prompts/generation-prompts.json and adjust load_pareval()."
        )

    cats_chosen = [c for _, _, c, _ in selected]
    print(f"[problems] stratified sample (seed={config.PAREVAL_SEED}): "
          f"{len(selected)} problems across {len(set(cats_chosen))} categories")
    for pid, _, category, _ in selected:
        print(f"[problems]   {category:12} {pid}")
    return problems


def load() -> List[Problem]:
    if config.PAREVAL_PATH:
        probs = load_pareval(config.PAREVAL_PATH, config.N_PROBLEMS)
        print(f"[problems] loaded {len(set(p.pid for p in probs))} ParEval pairs")
    else:
        probs = load_smoke()
        print(f"[problems] SMOKE MODE: {len(set(p.pid for p in probs))} bundled pairs")
        print("[problems] set PAREVAL_PATH in config.py for the real run")
    return probs


def preamble(modality):
    return _OMP_PREAMBLE if modality == "omp" else _PREAMBLE
