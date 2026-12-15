"""
Analysis.

Computes the quantities the pilot exists to produce:
  - pass@1 per condition x modality, as a mean of PER-PROBLEM pass rates
    with a CI computed across problems (not pooled samples -- see mean_ci)
  - effective vs nominal sample size, so within-problem duplication is
    visible rather than hidden inside an overconfident interval
  - two secondary mechanism-level metrics: cross-model divergence and
    within-model self-consistency
  - the parallelism gap at each precision, absolute and as a ratio
  - the change in the gap between conditions, with a paired test
  - a power estimate: how many samples the full run needs

Ends with an explicit GO / ADJUST / PIVOT recommendation against the
thresholds in config.py, so the decision is made by the numbers rather
than by eyeballing a table.

Statistical note (why per-problem, not per-sample): at TEMPERATURE=0.2
(matching ParEval's own default -- checked directly against
generate/generate.py rather than assumed), a large fraction of samples
within a problem come back byte-identical -- confirmed by hand: 10/20
within-model sample pairs identical in the 5-problem validation run. That's
not a defect; low temperature is the right choice for pass@1 (optimal
sampling temperature rises with k, and low temp maximizes pass@1). But it
means repeated samples of one problem are not independent draws, so a
Wilson interval over pooled samples has a real effective n smaller than its
nominal n and is overconfident. Collapsing each problem's samples to one
per-problem rate first, then computing the CI across problems (the true
unit of random variation -- which task did we happen to draw), is the
honest version. See mean_ci() and distinct_per_problem().
"""

import json
import math
from collections import Counter, defaultdict

import config

try:
    from scipy import stats
    import numpy as np
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

GRADE_LABELS = ["fail", "compiles", "runs", "racy", "free"]  # short labels for grades 0-4


def wilson(k, n, z=1.96):
    """Wilson score interval -- behaves properly near 0 and 1, unlike normal approx.
    Used only for the graded breakdown's descriptive proportions, not for the
    pass@1 headline (see mean_ci -- pooled samples aren't independent draws)."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def mean_ci(values, alpha=0.05):
    """CI for the mean of per-problem pass rates, treating each PROBLEM (not
    each sample) as one independent observation. Point estimate is
    identical to the pooled sample-level proportion whenever every problem
    has the same sample count (true here) -- only the interval changes."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean = sum(values) / n
    if n < 2:
        return (mean, mean, mean)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    se = math.sqrt(var / n)
    tcrit = stats.t.ppf(1 - alpha / 2, df=n - 1) if HAVE_SCIPY else 1.96
    half = tcrit * se
    return (mean, max(0.0, mean - half), min(1.0, mean + half))


def load():
    path = config.RESULTS / "evaluations.jsonl"
    if not path.exists():
        raise SystemExit("No evaluations found. Run generate.py then evaluate.py first.")
    return [json.loads(l) for l in path.open()]


def load_generations():
    """condition -> generation records (with code). evaluations.jsonl doesn't
    carry the code, needed for the divergence/self-consistency metrics."""
    out = {}
    for c in config.CONDITIONS:
        path = config.RESULTS / f"generations_{c['name']}.jsonl"
        out[c["name"]] = [json.loads(l) for l in path.open()] if path.exists() else []
    return out


def per_problem_rates(recs):
    """(condition, modality, pid) -> fraction of samples correct."""
    agg = defaultdict(lambda: [0, 0])
    for r in recs:
        key = (r["condition"], r["modality"], r["pid"])
        agg[key][1] += 1
        if r["grade"] >= config.PASS_THRESHOLD:
            agg[key][0] += 1
    return {k: v[0] / v[1] for k, v in agg.items()}, agg


def rates_for(rates, cond, modality):
    """Per-problem rates dict -> list of rates for one (condition, modality),
    i.e. the unit-of-analysis-is-the-problem sample that mean_ci() consumes."""
    return [v for (c, m, _p), v in rates.items() if c == cond and m == modality]


def distinct_per_problem(gens_by_cond):
    """(condition, modality, pid) -> number of distinct completions among its
    samples. Nominal sample count minus this is duplication a pooled
    interval would otherwise hide."""
    out = {}
    groups = defaultdict(set)
    for cond, recs_g in gens_by_cond.items():
        for r in recs_g:
            groups[(cond, r["modality"], r["pid"])].add(r["code"])
    for k, v in groups.items():
        out[k] = len(v)
    return out


def self_consistency(gens_by_cond):
    """condition -> mean, across (pid, modality) groups, of the fraction of
    that group's own samples matching its single most common completion.
    1.0 = fully deterministic across samples; lower = more sample-to-sample
    diversity. If quantization increases output entropy, Q4_K_M's value
    here should be visibly lower than Q8_0's, even if pass@1 comes back flat."""
    out = {}
    for cond, recs_g in gens_by_cond.items():
        groups = defaultdict(list)
        for r in recs_g:
            groups[(r["pid"], r["modality"])].append(r["code"])
        group_rates = []
        for codes in groups.values():
            if not codes:
                continue
            counts = Counter(codes)
            group_rates.append(max(counts.values()) / len(codes))
        out[cond] = sum(group_rates) / len(group_rates) if group_rates else float("nan")
    return out


def paired_diff_stats(xs, ys, label):
    """Shared paired-difference summary: mean drop, sd, Cohen's d (paired),
    and problems-needed-for-80%-power, using the same heuristic (n =
    ceil((2.8/d)^2)) already used for the pass@1 metric. Returns
    (mean_diff, sd, cohens_d) so callers can reuse sd for MDE calculations."""
    diffs = [x - y for x, y in zip(xs, ys)]
    n = len(diffs)
    md = sum(diffs) / n
    sd = (sum((d - md) ** 2 for d in diffs) / max(1, n - 1)) ** 0.5
    print(f"Mean per-problem drop ({label}): {md:+.3f} (sd {sd:.3f}, n={n})")
    d_eff = md / sd if sd > 0 else float("nan")
    if sd > 0:
        print(f"Effect size (Cohen's d, paired): {d_eff:.3f}")
        if abs(d_eff) > 0.01:
            need = math.ceil((2.8 / d_eff) ** 2)
            print(f"Problems needed for 80% power at alpha=.05: ~{need}")
    return md, sd, d_eff


def mean_grade_per_problem(recs, modality="omp"):
    """(condition) -> {pid: mean grade 0-4} for a given modality, using ALL
    problems -- unlike pass@1, the graded scale has headroom on the 10
    problems that were 0-vs-0 under pass@1 (a problem can differ in mean
    grade -- e.g. compile_fail vs runs -- even if neither ever reaches
    race_free)."""
    agg = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["modality"] == modality:
            agg[r["condition"]][r["pid"]].append(r["grade"])
    return {cond: {pid: sum(g) / len(g) for pid, g in pids.items()}
            for cond, pids in agg.items()}


def transition_matrix(grades_a, grades_b, pids):
    """Discretize each problem's mean grade (rounded, clamped 0-4) per
    condition, then count problems by (grade_under_a, grade_under_b). Same
    rounding as the mean-grade metric above, so the matrix and the paired
    stat describe the same quantity at different resolutions."""
    mat = [[0] * 5 for _ in range(5)]
    moves = []
    for pid in pids:
        la = max(0, min(4, round(grades_a.get(pid, 0.0))))
        lb = max(0, min(4, round(grades_b.get(pid, 0.0))))
        mat[la][lb] += 1
        if la != lb:
            moves.append((pid, la, lb))
    return mat, moves


def min_detectable_effect(sd_observed, n, z=2.8):
    """Inverts the 'problems needed for power' heuristic: given a fixed n
    and the sd of per-problem differences already observed in this pilot,
    what's the smallest true mean difference this design could detect at
    80% power / alpha=.05? Same z=2.8 constant as power_need's n=ceil((2.8/d)^2)
    -- this is that formula solved for d instead of n."""
    d_min = z / math.sqrt(n)
    return d_min, d_min * sd_observed


def cross_model_divergence(gens_by_cond, conds):
    """Fraction of (pid, modality, sample) triples where the two extreme
    conditions' completions differ. Sample indices are paired by matching
    seed (config.SEED_BASE + sample is identical across conditions), which
    is the natural pairing for "did quantization change what the model
    wrote". Compares conds[0] vs conds[-1] (the precision extremes) rather
    than conds[0] vs conds[1] -- with 3+ conditions, conds[1] is a middle
    precision level, not the most-quantized one."""
    if len(conds) < 2:
        return float("nan")
    base, prim = conds[0], conds[-1]
    a = {(r["pid"], r["modality"], r["sample"]): r["code"] for r in gens_by_cond.get(base, [])}
    b = {(r["pid"], r["modality"], r["sample"]): r["code"] for r in gens_by_cond.get(prim, [])}
    keys = set(a) & set(b)
    if not keys:
        return float("nan")
    diff = sum(1 for k in keys if a[k] != b[k])
    return diff / len(keys)


def common_pids(rates, conds, modality):
    """pids present for every condition in `conds`, for a given modality."""
    sets = [{p for (c, m, p) in rates if c == cc and m == modality} for cc in conds]
    return sorted(set.intersection(*sets)) if sets else []


def build_rate_matrix(rates, ordered_conds, modality, pids):
    """(n_pids x len(ordered_conds)) matrix of per-problem pass rates, for
    scipy.stats.page_trend_test (rows=blocks/problems, cols=treatments)."""
    return [[rates[(c, modality, p)] for c in ordered_conds] for p in pids]


def estimate_trend_variance(rates, ordered_conds, modality, pids):
    """OLS estimate of (between_problem_sd, residual_sd) for
    pass_rate ~ problem_intercept + step*slope, step indexing ordered_conds
    (increasing precision). Calibrates the trend-design MDE simulation on
    this pilot's own observed variability -- same principle as
    min_detectable_effect() uses for the pairwise design."""
    k = len(ordered_conds)
    n = len(pids)
    if n < 2:
        return None
    Y = np.array(build_rate_matrix(rates, ordered_conds, modality, pids))
    steps = np.arange(k) - (k - 1) / 2.0
    row_means = Y.mean(axis=1, keepdims=True)
    centered = Y - row_means
    denom = n * (steps ** 2).sum()
    slope = float((centered * steps).sum() / denom) if denom > 0 else 0.0
    resid = centered - slope * steps
    residual_sd = float(resid.std(ddof=1)) if resid.size > k else float(resid.std())
    between_sd = float(row_means.std(ddof=1))
    return {"n": n, "k": k, "slope": slope, "residual_sd": residual_sd,
            "between_problem_sd": between_sd}


def simulate_page_power(n_blocks, k, effect_per_step, between_sd, noise_sd,
                         n_reps=600, alpha=0.05, seed=0):
    """Empirical power of Page's L (as scipy actually computes it) under a
    simple additive generative model calibrated on this pilot's observed
    variability: block_i ~ N(0, between_sd); y_ij = block_i +
    effect_per_step*step_j + N(0, noise_sd). No closed-form power formula
    for Page's L is assumed reliable here -- this simulates directly against
    the real test rather than deriving/trusting one from scratch."""
    rng = np.random.default_rng(seed)
    steps = np.arange(k) - (k - 1) / 2.0
    rejections = 0
    for _ in range(n_reps):
        block = rng.normal(0, max(between_sd, 1e-9), size=(n_blocks, 1))
        noise = rng.normal(0, max(noise_sd, 1e-9), size=(n_blocks, k))
        Y = block + effect_per_step * steps + noise
        res = stats.page_trend_test(Y, method="asymptotic")
        if res.pvalue < alpha:
            rejections += 1
    return rejections / n_reps


def min_detectable_trend_effect(var_est, n_blocks=60, target_power=0.80, alpha=0.05):
    """Binary search for the smallest per-step pass-rate effect (0-1) giving
    target_power at n_blocks, calibrated on this pilot's observed
    between/within-problem variability. Returns None if there wasn't enough
    observed variability to calibrate a simulation."""
    if var_est is None or var_est["residual_sd"] <= 0:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(9):
        mid = (lo + hi) / 2
        p = simulate_page_power(n_blocks, var_est["k"], mid,
                                 var_est["between_problem_sd"], var_est["residual_sd"])
        if p < target_power:
            lo = mid
        else:
            hi = mid
    return hi


def report():
    recs = load()
    rates, agg = per_problem_rates(recs)
    conds = [c["name"] for c in config.CONDITIONS]
    labels = {c["name"]: c["label"] for c in config.CONDITIONS}

    print("=" * 68)
    print("PILOT RESULTS")
    print("=" * 68)
    if config.PASS_THRESHOLD < 4:
        print(f"\nNOTE: PASS_THRESHOLD={config.PASS_THRESHOLD} -- pass@1 below counts grade 3")
        print("(passed tests, TSan flagged a race) as correct. Race detection is not")
        print("trusted yet (GCC+TSan false-positives on integer OpenMP reductions).")
        print("Raw grades are still recorded in full in evaluations.jsonl.")

    # ---- pass@1 table ----
    # Unit of analysis is the PROBLEM, not the sample -- see module docstring
    # for why (samples within a problem aren't independent draws at temp=0.2).
    gens_by_cond = load_generations()
    dist = distinct_per_problem(gens_by_cond)
    print("\npass@1 by condition and modality (CI across problems, not pooled samples)\n")
    print(f"{'condition':<20} {'modality':<10} {'pass@1':>8}  {'95% CI':>16}  "
          f"{'n_problems':>10}  {'n_nominal':>9}  {'n_effective':>11}")
    print("-" * 90)
    summary = {}
    for c in conds:
        for m in config.MODALITIES:
            problem_rates = rates_for(rates, c, m)
            p, lo, hi = mean_ci(problem_rates)
            summary[(c, m)] = p
            n_nominal = sum(1 for r in recs if r["condition"] == c and r["modality"] == m)
            pids_here = [pid for (cc, mm, pid) in rates if cc == c and mm == m]
            n_effective = sum(dist.get((c, m, pid), 0) for pid in pids_here)
            print(f"{labels[c]:<20} {m:<10} {p:>8.3f}  [{lo:.3f}, {hi:.3f}]  "
                  f"{len(problem_rates):>10}  {n_nominal:>9}  {n_effective:>11}")
    if any(dist.get((c, m, pid), n_nominal) < n_nominal for c in conds for m in config.MODALITIES
           for pid in [p for (cc, mm, p) in rates if cc == c and mm == m]):
        print("\nn_effective < n_nominal means duplicate completions within a problem --")
        print("expected at low temperature (see module docstring), not a defect. Reported")
        print("here rather than hidden inside an overconfident sample-pooled interval.")

    # ---- secondary metrics: mechanism-level, not just outcome-level ----
    print("\nSecondary metrics (from generations, not evaluations)\n")
    sc = self_consistency(gens_by_cond)
    for c in conds:
        val = sc.get(c, float("nan"))
        print(f"  {labels[c]:<22} within-model self-consistency: {val:.3f}  "
              f"(1.0 = samples always identical)")
    if len(conds) >= 2:
        div = cross_model_divergence(gens_by_cond, conds)
        print(f"\n  Cross-model divergence ({labels[conds[-1]]} vs {labels[conds[0]]}): "
              f"{div:.3f} of same-seed sample pairs produced different code")
        base_sc, prim_sc = sc.get(conds[0]), sc.get(conds[-1])
        if base_sc is not None and prim_sc is not None and prim_sc < base_sc - 0.05:
            print("  Most-quantized condition is less self-consistent than baseline --")
            print("  quantization may be increasing output entropy even where pass@1 looks flat.")

    # ---- graded breakdown ----
    print("\nGraded outcome distribution (proportion)\n")
    print(f"{'condition':<20} {'modality':<10} " +
          "  ".join(f"{g:>12}" for g in
                    ["compile_fail", "compiles", "runs", "racy", "race_free"]))
    print("-" * 68)
    for c in conds:
        for m in config.MODALITIES:
            sub = [r for r in recs if r["condition"] == c and r["modality"] == m]
            n = len(sub) or 1
            row = [sum(1 for r in sub if r["grade"] == g) / n for g in range(5)]
            print(f"{labels[c]:<20} {m:<10} " +
                  "  ".join(f"{v:>12.3f}" for v in row))

    # ---- parallelism gap ----
    print("\nParallelism gap (serial pass@1 - omp pass@1)\n")
    gaps = {}
    for c in conds:
        s, o = summary.get((c, "serial"), 0), summary.get((c, "omp"), 0)
        absolute = s - o
        ratio = (o / s) if s > 0 else float("nan")
        gaps[c] = absolute
        print(f"  {labels[c]:<22} absolute={absolute:+.3f}   "
              f"retention ratio={ratio:.3f}")

    if len(conds) >= 2:
        base, prim = conds[0], conds[-1]
        delta = gaps[prim] - gaps[base]
        print(f"\n  Change in gap ({labels[prim]} vs {labels[base]}): {delta:+.3f}")
        print("  Positive means quantization widened the gap.")

    if len(conds) >= 3:
        gap_seq = [gaps[c] for c in conds]  # config order: Q8_0, Q5_K_M, Q4_K_M
        eps = 1e-9
        nonincreasing = all(gap_seq[i] >= gap_seq[i + 1] - eps for i in range(len(gap_seq) - 1))
        nondecreasing = all(gap_seq[i] <= gap_seq[i + 1] + eps for i in range(len(gap_seq) - 1))
        seq_str = " -> ".join(f"{v:+.3f}" for v in gap_seq)
        if nonincreasing and nondecreasing:
            print(f"\nGap is flat across all three precision levels ({seq_str}).")
        elif nonincreasing:
            print(f"\nGap moves monotonically DOWN as precision drops ({seq_str}).")
        elif nondecreasing:
            print(f"\nGap moves monotonically UP as precision drops ({seq_str}).")
        else:
            print(f"\nGap does NOT move monotonically across precision levels -- it bounces ({seq_str}).")

    # ---- PRIMARY TEST: monotonic trend across all three precision levels ----
    # Page's L, not Jonckheere-Terpstra: JT assumes independent samples per
    # group, but this is a repeated-measures design -- the SAME problems
    # measured at all three precision levels -- so JT would discard the
    # problem pairing and lose power. Page's L is the nonparametric trend
    # test built for exactly this randomized-block structure.
    trend_res, pids_trend, ordered_trend = None, [], []
    if HAVE_SCIPY and len(conds) >= 3:
        print("\n" + "=" * 68)
        print("PRIMARY TEST: monotonic trend across precision (Page's L)")
        print("=" * 68)
        ordered_trend = list(reversed(conds))  # config order is decreasing
                                                 # precision (Q8_0..Q4_K_M);
                                                 # reverse so predicted mean
                                                 # increases left-to-right,
                                                 # matching page_trend_test's
                                                 # default column ordering
        pids_trend = common_pids(rates, ordered_trend, "omp")
        print(f"Repeated-measures design: {len(pids_trend)} OpenMP problems, each measured at")
        print(f"all 3 precision levels. Predicted increasing order: "
              f"{' < '.join(labels[c] for c in ordered_trend)}")
        if len(pids_trend) >= 3:
            Y = build_rate_matrix(rates, ordered_trend, "omp", pids_trend)
            trend_res = stats.page_trend_test(Y, method="asymptotic")
            print(f"\nL statistic={trend_res.statistic:.1f}, p={trend_res.pvalue:.4f} "
                  f"(one-sided: pass rate rises monotonically with precision)")
            p_clamped = min(max(trend_res.pvalue, 1e-300), 1 - 1e-16)
            z = stats.norm.isf(p_clamped)
            r_eff = z / math.sqrt(len(pids_trend))
            print(f"Effect size (rank-based z-to-r, same family as Wilcoxon effect sizes): "
                  f"{r_eff:.3f}")
            concordant = sum(1 for row in Y if row[0] <= row[1] <= row[2])
            reverse = sum(1 for row in Y if row[0] >= row[1] >= row[2] and row[0] != row[2])
            print(f"{concordant}/{len(pids_trend)} problems weakly monotonic in the predicted "
                  f"direction (Q4_K_M<=Q5_K_M<=Q8_0 pass rate)")
            print(f"{reverse}/{len(pids_trend)} weakly monotonic in the REVERSE direction")
        else:
            print("Too few problems with all three conditions present -- skipping.")

    # ---- pairwise (Q8 vs Q4 only), for comparison against the trend design ----
    print("\n" + "=" * 68)
    print("PAIRWISE (Q8_0 vs Q4_K_M only, ignoring Q5_K_M) -- for comparison")
    print("=" * 68)

    # ---- paired test on OpenMP problems: pass@1 (binary, headroom-limited) ----
    pass1_sd, pass1_pvalue = None, None
    if HAVE_SCIPY and len(conds) >= 2:
        base, prim = conds[0], conds[-1]
        pids_omp = sorted({r["pid"] for r in recs if r["modality"] == "omp"})
        a = [rates.get((base, "omp", p), 0.0) for p in pids_omp]
        b = [rates.get((prim, "omp", p), 0.0) for p in pids_omp]
        paired = [(x, y) for x, y in zip(a, b) if not (x == 0 and y == 0)]
        print(f"\n--- pass@1 (binary), {len(pids_omp)} OpenMP problems, "
              f"{len(pids_omp) - len(paired)} excluded as 0-vs-0 ---")
        if len(paired) >= 5:
            xs, ys = zip(*paired)
            try:
                w = stats.wilcoxon(xs, ys)
                pass1_pvalue = w.pvalue
                print(f"Paired Wilcoxon (n={len(paired)}): "
                      f"statistic={w.statistic:.1f}, p={w.pvalue:.4f}")
            except ValueError as e:
                print(f"Paired test not computable: {e}")
            _, pass1_sd, _ = paired_diff_stats(xs, ys, "pass@1")

    # ---- sensitivity comparison: trend design vs pairwise ----
    if trend_res is not None and pass1_pvalue is not None:
        more_sensitive = "TREND" if trend_res.pvalue < pass1_pvalue else "PAIRWISE"
        print(f"\n--- sensitivity: trend p={trend_res.pvalue:.4f} vs pairwise p={pass1_pvalue:.4f} "
              f"-- {more_sensitive} design gives the smaller p-value here ---")

    # ---- paired test on OpenMP problems: graded scale (0-4, full headroom) ----
    # Unlike pass@1, this uses ALL omp problems, including the ones excluded
    # above as 0-vs-0 -- a problem can differ in mean grade (e.g. compile_fail
    # vs runs) even when neither condition ever reaches race_free, so this
    # metric has headroom pass@1 structurally cannot.
    if HAVE_SCIPY and len(conds) >= 2:
        base, prim = conds[0], conds[-1]
        grades_by_cond = mean_grade_per_problem(recs, modality="omp")
        pids_graded = sorted(set(grades_by_cond.get(base, {})) & set(grades_by_cond.get(prim, {})))
        print(f"\n--- graded scale (0-4, mean per problem), {len(pids_graded)} OpenMP problems, "
              f"none excluded ---")
        if len(pids_graded) >= 5:
            xs = [grades_by_cond[base][p] for p in pids_graded]
            ys = [grades_by_cond[prim][p] for p in pids_graded]
            try:
                w = stats.wilcoxon(xs, ys)
                print(f"Paired Wilcoxon (n={len(pids_graded)}): "
                      f"statistic={w.statistic:.1f}, p={w.pvalue:.4f}")
            except ValueError as e:
                print(f"Paired test not computable: {e}")
            paired_diff_stats(xs, ys, "mean grade")

            # ---- transition matrix (Q8_0 vs Q4_K_M, the two extremes) ----
            mat, moves = transition_matrix(grades_by_cond[base], grades_by_cond[prim], pids_graded)
            print(f"\nTransition matrix: rows={labels[base]} grade level, "
                  f"cols={labels[prim]} grade level (rounded mean, 0-4)\n")
            header = "              " + "".join(f"{g:>9}" for g in GRADE_LABELS)
            print(header)
            for i, row in enumerate(mat):
                print(f"  {GRADE_LABELS[i]:<10}" + "".join(f"{v:>9}" for v in row))
            if moves:
                print(f"\n{len(moves)}/{len(pids_graded)} problems moved grade level "
                      f"({labels[prim]} vs {labels[base]}):")
                for pid, la, lb in moves:
                    direction = "UP" if lb > la else "DOWN"
                    print(f"  {pid:<45} {GRADE_LABELS[la]:>9} -> {GRADE_LABELS[lb]:<9} ({direction})")
            else:
                print("\nNo problems moved grade level.")

            # ---- three-level transition: does Q5_K_M sit on the line? ----
            # Monotonic degradation (Q5 between Q8 and Q4) is different
            # evidence from bouncing (Q5 outside that range) -- a moved
            # problem could still be noise if the middle precision doesn't
            # track the direction of the Q8->Q4 change.
            if len(conds) >= 3 and moves:
                mid = conds[1]  # Q5_K_M -- the precision level between base/prim
                mid_grades = grades_by_cond.get(mid, {})
                print(f"\nThree-level transition: does {labels[mid]} sit on the line between "
                      f"{labels[base]} and {labels[prim]}?\n")
                on_line = 0
                counted = 0
                for pid, la, lb in moves:
                    gm = mid_grades.get(pid)
                    if gm is None:
                        continue
                    counted += 1
                    lm = max(0, min(4, round(gm)))
                    lo_, hi_ = (la, lb) if la <= lb else (lb, la)
                    on = lo_ <= lm <= hi_
                    on_line += on
                    status = "ON-LINE (monotonic)" if on else "OFF-LINE (bounced)"
                    print(f"  {pid:<45} Q8_0={GRADE_LABELS[la]:<9} "
                          f"Q5_K_M={GRADE_LABELS[lm]:<9} Q4_K_M={GRADE_LABELS[lb]:<9}  {status}")
                if counted:
                    print(f"\n{on_line}/{counted} moved problems show monotonic degradation "
                          f"through Q5_K_M; {counted - on_line}/{counted} bounce off the "
                          "direct Q8_0->Q4_K_M line.")

    # ---- minimum detectable effect for pass@1 at n=60 ----
    # ParEval's full OpenMP problem set. Rather than report an absence of
    # significance, state the bound: given the per-problem variability
    # already observed in this pilot (pass1_sd, from the paired pass@1 test
    # above), what's the smallest true effect n=60 could actually detect?
    if pass1_sd is not None and pass1_sd > 0:
        d_min, mde = min_detectable_effect(pass1_sd, n=60)
        print(f"\n--- minimum detectable effect, pass@1, n=60 (all ParEval OpenMP problems) ---")
        print(f"Smallest detectable Cohen's d at 80% power/alpha=.05: {d_min:.3f}")
        print(f"Using this pilot's observed sd ({pass1_sd:.3f}) of per-problem pass@1 drop,")
        print(f"that's a minimum detectable mean per-problem drop of {mde:.3f}.")
        print(f"(config.MIN_INTERESTING_DELTA = {config.MIN_INTERESTING_DELTA} for reference --")
        print("a true effect near or below that threshold would likely go undetected")
        print("even at full ParEval scale, on pass@1 alone.)")

    # ---- minimum detectable effect under the TREND design at n=60 ----
    if HAVE_SCIPY and len(conds) >= 3 and len(pids_trend) >= 2:
        var_est = estimate_trend_variance(rates, ordered_trend, "omp", pids_trend)
        mde_step = min_detectable_trend_effect(var_est, n_blocks=60) if var_est else None
        print(f"\n--- minimum detectable effect, TREND design, n=60 (Monte Carlo, "
              f"calibrated on this pilot) ---")
        if mde_step is not None:
            total_span = mde_step * (var_est["k"] - 1)
            print(f"Calibration: between-problem sd={var_est['between_problem_sd']:.3f}, "
                  f"residual sd={var_est['residual_sd']:.3f} (n={var_est['n']} problems)")
            print(f"Smallest detectable per-step pass-rate effect at 80% power/alpha=.05: "
                  f"{mde_step:.3f}")
            print(f"-> smallest detectable Q4_K_M-to-Q8_0 pass-rate span at n=60: {total_span:.3f}")
            print("(Simulated directly against scipy.stats.page_trend_test using this pilot's")
            print("observed between/within-problem variance -- no closed-form power formula")
            print("for Page's L is assumed reliable enough to derive analytically here.)")
        else:
            print("Not enough observed variability to calibrate a simulation.")

    # ---- decision ----
    print("\n" + "=" * 68)
    print("PILOT DECISION")
    print("=" * 68)
    base = conds[0]
    baseline_omp = summary.get((base, "omp"), 0)
    delta = (gaps[conds[-1]] - gaps[base]) if len(conds) >= 2 else 0
    if trend_res is not None:
        print(f"(Trend test: L={trend_res.statistic:.1f}, p={trend_res.pvalue:.4f} -- "
              f"see PRIMARY TEST above for the full picture)")

    if baseline_omp < config.FLOOR_THRESHOLD:
        print(f"PIVOT METRIC. Baseline OpenMP pass@1 is {baseline_omp:.3f}, below the")
        print(f"floor threshold of {config.FLOOR_THRESHOLD}. There is not enough headroom")
        print("to measure degradation with pass@1. Switch the primary metric to the")
        print("graded scale (already recorded above) and rerun the analysis.")
    elif abs(delta) < config.MIN_INTERESTING_DELTA:
        print(f"ADJUST. Gap change (Q8_0 vs Q4_K_M) is {delta:+.3f}, below the "
              f"{config.MIN_INTERESTING_DELTA} threshold. The effect may be real but")
        print("underpowered at this sample size. See the trend test and both MDE bounds")
        print("above -- sub-4-bit is out of scope (§3.3 scoping decision, not a gap), so")
        print("the lever here is SAMPLES_PER_PROBLEM and/or the full 60-problem ParEval set,")
        print("not adding more precision levels.")
    else:
        print(f"GO. Baseline OpenMP pass@1 is {baseline_omp:.3f} (adequate headroom) and")
        print(f"the gap changes by {delta:+.3f}, above the interesting threshold.")
        print("Scale to the full design: all three precision levels, 60 problems.")

    print("\nNote: pilot n is small by design. Treat this as a decision about")
    print("whether to proceed, not as evidence about the hypothesis itself.")


if __name__ == "__main__":
    report()
