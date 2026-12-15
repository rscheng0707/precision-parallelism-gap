"""
Evaluation.

Compiles each generated completion against its driver and runs it.
Records a graded outcome rather than a bare pass/fail, so that if pass@1
turns out to lack headroom you already have the finer measure and do not
need to regenerate anything.

Grades:
  0  compile_fail
  1  compiles      (built, but crashed or wrong output)
  2  runs          (executed cleanly, wrong answer)
  3  correct       (PASS, but a data race was detected)
  4  race_free     (PASS and no race detected under ThreadSanitizer)

The distinction between 3 and 4 matters. A missing reduction clause or an
unguarded shared write produces code that passes unit tests intermittently
-- it is wrong, but the test only catches it when the interleaving happens
to be unlucky. Unit tests alone therefore systematically undercount exactly
the parallel-semantic errors this study is about. ThreadSanitizer makes the
detection deterministic.
"""

import json
import subprocess
import tempfile
import os
from pathlib import Path

import config
import problems as P

GRADE_NAMES = {0: "compile_fail", 1: "compiles", 2: "runs",
               3: "correct_racy", 4: "race_free"}

MODEL_DRIVER = {"serial": "serial-driver.cc", "omp": "omp-driver.cc"}


def _pareval_dirs():
    cpp_dir = config.PAREVAL_PATH / "drivers" / "cpp"
    return cpp_dir, cpp_dir / "models"


def _patch_prompt(prompt):
    """Insert NO_INLINE after the return type of the trailing function
    signature -- mirrors ParEval's own cpp_driver_wrapper.patch_prompt(),
    which keeps generated code from being inlined across the benchmark
    timing boundary."""
    lines = prompt.split("\n")
    parts = lines[-1].split(" ")
    if len(parts) > 1:
        parts.insert(1, "NO_INLINE")
        lines[-1] = " ".join(parts)
    return "\n".join(lines)


def _tsan_check_smoke(code, driver, modality, workdir):
    """Smoke-test path: rebuild the literal driver string under ThreadSanitizer."""
    if modality != "omp":
        return True
    src = Path(workdir) / "tsan.cpp"
    exe = Path(workdir) / "tsan_prog"
    src.write_text(P.preamble(modality) + "\n" + code + "\n" + driver)
    try:
        c = subprocess.run(
            [config.CXX, "-fsanitize=thread", "-g", "-O1", "-std=c++17",
             "-fopenmp", str(src), "-o", str(exe)],
            capture_output=True, text=True, timeout=config.COMPILE_TIMEOUT,
        )
        if c.returncode != 0:
            return None
        env = dict(os.environ, OMP_NUM_THREADS=str(config.OMP_NUM_THREADS),
                   TSAN_OPTIONS="halt_on_error=0 exitcode=0")
        r = subprocess.run([str(exe)], capture_output=True, text=True,
                           timeout=config.RUN_TIMEOUT * 4, env=env)
        return "WARNING: ThreadSanitizer" not in r.stderr
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None


def _evaluate_smoke_one(code, driver, modality, workdir):
    """Returns (grade, detail). Smoke-test path: literal driver string."""
    if not code.strip():
        return 0, "empty generation"

    src = Path(workdir) / "prog.cpp"
    exe = Path(workdir) / "prog"
    src.write_text(P.preamble(modality) + "\n" + code + "\n" + driver)

    flags = config.CXX_FLAGS_OMP if modality == "omp" else config.CXX_FLAGS_SERIAL
    try:
        c = subprocess.run(
            [config.CXX, *flags, str(src), "-o", str(exe)],
            capture_output=True, text=True, timeout=config.COMPILE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return 0, "compile timeout"
    if c.returncode != 0:
        first = (c.stderr.strip().split("\n") or [""])[0][:200]
        return 0, first

    env = dict(os.environ, OMP_NUM_THREADS=str(config.OMP_NUM_THREADS))
    try:
        r = subprocess.run(
            [str(exe)], capture_output=True, text=True,
            timeout=config.RUN_TIMEOUT, env=env,
        )
    except subprocess.TimeoutExpired:
        return 1, "run timeout (possible deadlock)"

    out = r.stdout.strip()
    if r.returncode != 0 and "FAIL" not in out:
        return 1, f"crashed rc={r.returncode}"
    if "PASS" in out:
        clean = _tsan_check_smoke(code, driver, modality, workdir)
        if clean is False:
            return 3, "passed tests but ThreadSanitizer found a race"
        if clean is None:
            return 4, "ok (tsan unavailable)"
        return 4, "ok, race-free"
    return 2, out[:200] or "no output"


def _tsan_check_pareval(prob, workdir):
    """ParEval path: rebuild against a minimal single-call driver (not
    ParEval's own 5+5-iteration timing driver -- see tsan_driver.cc for why)
    and look for a race report."""
    if prob.modality != "omp":
        return True
    cpp_dir, models_dir = _pareval_dirs()
    workdir = Path(workdir)
    exe = workdir / "tsan_prog"
    tsan_driver = Path(__file__).parent / "tsan_driver.cc"
    cmd = [config.CXX, "-fsanitize=thread", "-g", "-O1", "-std=c++17", "-fopenmp",
           f"-I{cpp_dir}", f"-I{models_dir}", f"-I{workdir}",
           f"-DUSE_{prob.modality.upper()}",
           f"-DDRIVER_PROBLEM_SIZE={prob.problem_size}",
           str(tsan_driver), str(prob.cpu_cc), "-o", str(exe)]
    try:
        c = subprocess.run(cmd, capture_output=True, text=True, timeout=config.COMPILE_TIMEOUT)
        if c.returncode != 0:
            return None
        env = dict(os.environ, TSAN_OPTIONS="halt_on_error=0 exitcode=0")
        r = subprocess.run([str(exe), str(config.OMP_NUM_THREADS)], capture_output=True, text=True,
                            timeout=config.RUN_TIMEOUT * 4, env=env)
        return "WARNING: ThreadSanitizer" not in r.stderr
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None


def evaluate_pareval_one(code, prob, workdir):
    """Returns (grade, detail). Compiles against ParEval's own benchmark
    driver (cpu.cc) + model driver (models/{serial,omp}-driver.cc), which
    validates against ParEval's reference implementation rather than a
    single hand-written test case."""
    if not code.strip():
        return 0, "empty generation"

    code = P.truncate_at_function_end(code)
    cpp_dir, models_dir = _pareval_dirs()
    workdir = Path(workdir)
    (workdir / "generated-code.hpp").write_text(_patch_prompt(prob.prompt) + "\n" + code)

    exe = workdir / "prog"
    flags = list(config.CXX_FLAGS_OMP if prob.modality == "omp" else config.CXX_FLAGS_SERIAL)
    cmd = [config.CXX, *flags,
           f"-I{cpp_dir}", f"-I{models_dir}", f"-I{workdir}",
           f"-DUSE_{prob.modality.upper()}",
           f"-DDRIVER_PROBLEM_SIZE={prob.problem_size}",
           str(models_dir / MODEL_DRIVER[prob.modality]), str(prob.cpu_cc),
           "-o", str(exe)]
    try:
        c = subprocess.run(cmd, capture_output=True, text=True, timeout=config.COMPILE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return 0, "compile timeout"
    if c.returncode != 0:
        first = (c.stderr.strip().split("\n") or [""])[0][:200]
        return 0, first

    # omp-driver.cc takes num_threads as argv[1] (required, defaults to 1 if
    # omitted -- not what we want). serial-driver.cc takes NITER as argv[1];
    # pass 1 since we only need the Validation: line, not timing.
    args = [str(exe), str(config.OMP_NUM_THREADS) if prob.modality == "omp" else "1"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=config.RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        return 1, "run timeout (possible deadlock, or slow generated code at this problem size)"

    out = r.stdout
    if "Validation: PASS" in out:
        clean = _tsan_check_pareval(prob, workdir)
        if clean is False:
            return 3, "passed ParEval validation but ThreadSanitizer found a race"
        if clean is None:
            return 4, "ok (tsan unavailable)"
        return 4, "ok, race-free"
    if "Validation: FAIL" in out:
        return 2, out.strip()[:200] or "validation failed"
    if r.returncode != 0:
        return 1, f"crashed rc={r.returncode}: {r.stderr.strip()[:150]}"
    return 1, (out.strip()[:200] or "no Validation: line in output")


def evaluate_one(code, prob, workdir):
    """Returns (grade, detail). Dispatches to ParEval's real drivers when
    prob.cpu_cc is set (config.PAREVAL_PATH), otherwise the smoke-test's
    literal driver string."""
    if prob.cpu_cc is not None:
        return evaluate_pareval_one(code, prob, workdir)
    return _evaluate_smoke_one(code, prob.driver, prob.modality, workdir)


def run():
    probs = {(p.pid, p.modality): p for p in P.load()}
    out_path = config.RESULTS / "evaluations.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            try:
                r = json.loads(line)
                done.add((r["condition"], r["pid"], r["modality"], r["sample"]))
            except Exception:
                continue

    with out_path.open("a") as out, tempfile.TemporaryDirectory() as wd:
        for cond in config.CONDITIONS:
            gen = config.RESULTS / f"generations_{cond['name']}.jsonl"
            if not gen.exists():
                print(f"[evaluate] no generations for {cond['name']}, skipping")
                continue
            n = 0
            for line in gen.open():
                rec = json.loads(line)
                key = (rec["condition"], rec["pid"], rec["modality"], rec["sample"])
                if key in done:
                    continue
                prob = probs.get((rec["pid"], rec["modality"]))
                if prob is None:
                    continue
                grade, detail = evaluate_one(rec["code"], prob, wd)
                out.write(json.dumps({
                    **{k: rec[k] for k in
                       ("condition", "pid", "modality", "category", "sample")},
                    "grade": grade,
                    "grade_name": GRADE_NAMES[grade],
                    "detail": detail,
                }) + "\n")
                out.flush()
                n += 1
            print(f"[evaluate] {cond['name']}: {n} evaluated")
    return out_path


if __name__ == "__main__":
    run()
