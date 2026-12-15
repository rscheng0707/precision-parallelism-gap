# §4 Results — tables

Pilot: 3 conditions × 20 problems × 2 modalities × 10 samples = **1200
generations, 1200 evaluations**, at `MAX_TOKENS=1024` (corrected from an
initial 400 — see §3.9 and Table 8). Source data `results/generations_*.jsonl`,
`results/evaluations.jsonl`. All numbers produced by `analyse.py`.

> **Note on an earlier draft of this file.** An earlier pass characterized the
> Q8→Q4 changes as a monotonic "cliff" — Q5_K_M tracking Q8_0, then a sharp
> drop at Q4_K_M. That reading used *rounded* grade levels and was wrong: at
> unrounded resolution, 3 of the 8 changed problems place Q5_K_M *outside* the
> Q8–Q4 range entirely, and the pattern re-confirms identically under the
> `MAX_TOKENS=1024` correction (Table 6). There is no cliff. It does not
> appear below.

---

## Table 1 — pass@1 by condition and modality

Unit of analysis is the problem; CI is across problems (§3.7). `PASS_THRESHOLD = 3`.

| Condition | Modality | pass@1 | 95% CI | n problems | n nominal | n effective |
|---|---|---|---|---|---|---|
| Q8_0 (baseline) | serial | 0.560 | [0.338, 0.782] | 20 | 200 | 94 |
| Q8_0 (baseline) | omp | 0.350 | [0.144, 0.556] | 20 | 200 | 91 |
| Q5_K_M (mid) | serial | 0.550 | [0.322, 0.778] | 20 | 200 | 94 |
| Q5_K_M (mid) | omp | 0.330 | [0.120, 0.540] | 20 | 200 | 89 |
| Q4_K_M (primary) | serial | 0.515 | [0.285, 0.745] | 20 | 200 | 84 |
| Q4_K_M (primary) | omp | 0.330 | [0.115, 0.545] | 20 | 200 | 102 |

`n effective` = distinct completions summed over problems, against 200 nominal
samples. Roughly half of all samples are duplicates of another sample of the
same problem — expected at temperature 0.2, and the reason intervals are
computed across problems rather than pooled samples.

Baseline OpenMP pass@1 of 0.350 is consistent with published ParEval results
for open models in this class (HPC-Coder-v2-6.7b: 31.17 across all parallel
execution models), which supports the harness being correctly wired.

Movement from the uncorrected (`MAX_TOKENS=400`) run is small and in the
expected direction: Q8_0 omp 0.345→0.350 (+0.005, the condition that had the
most truncated completions), Q5_K_M and Q4_K_M unchanged to 3 decimals. This
is consistent with what fixing an unevenly-distributed confound should do —
move the baseline up slightly, leave the others alone — rather than a
wholesale change in the result.

## Table 2 — graded outcome distribution (proportion of samples)

| Condition | Modality | compile_fail | compiles | runs | correct_racy | race_free |
|---|---|---|---|---|---|---|
| Q8_0 | serial | 0.225 | 0.055 | 0.160 | 0.000 | 0.560 |
| Q8_0 | omp | 0.315 | 0.000 | 0.335 | 0.100 | 0.250 |
| Q5_K_M | serial | 0.220 | 0.030 | 0.200 | 0.000 | 0.550 |
| Q5_K_M | omp | 0.330 | 0.000 | 0.340 | 0.085 | 0.245 |
| Q4_K_M | serial | 0.280 | 0.025 | 0.180 | 0.000 | 0.515 |
| Q4_K_M | omp | 0.355 | 0.000 | 0.315 | 0.065 | 0.265 |

`correct_racy` is non-zero only for OpenMP, as expected. Its values
(0.100 / 0.085 / 0.065) should not be interpreted as a race rate: see §3.6.

## Table 3 — parallelism gap across precision levels

| Condition | serial pass@1 | omp pass@1 | Absolute gap | Retention ratio |
|---|---|---|---|---|
| Q8_0 | 0.560 | 0.350 | +0.210 | 0.625 |
| Q5_K_M | 0.550 | 0.330 | +0.220 | 0.600 |
| Q4_K_M | 0.515 | 0.330 | +0.185 | 0.641 |

Change in gap, Q4_K_M vs Q8_0: **−0.025** (positive would mean quantization
widened the gap).

**The gap is not monotonic in precision** (+0.210 → +0.220 → +0.185): it rises
slightly at Q5_K_M before falling at Q4_K_M. The excursion is well inside the
interval width and should be read as noise, not structure.

## Table 4 — hypothesis tests, OpenMP

| Test | Metric | n | Statistic | p | Effect size | n for 80% power |
|---|---|---|---|---|---|---|
| **Page's L (primary)** | pass@1, 3 levels | 20 | L = 243.0 | 0.318 | r = 0.106 | — |
| Wilcoxon signed-rank | pass@1, Q8 vs Q4 | 10 | W = 2.0 | 0.375 | d = 0.296 | ~90 |
| Wilcoxon signed-rank | mean grade, Q8 vs Q4 | 20 | W = 13.5 | 0.528 | d = 0.140 | ~398 |

No test reaches significance. Mean per-problem drop (Q8→Q4) is +0.040
(sd 0.135) on pass@1 and +0.085 (sd 0.605) on mean grade.

Compared to the uncorrected run, removing the truncation confound moved every
number in the expected direction — p dropped (0.438→0.375 pairwise,
0.406→0.318 trend), effect size grew (d: 0.212→0.296), and the power
requirement roughly halved (~176→~90 problems). The effect got cleaner, not
different: still not significant at n=20, but the pairwise design now needs
under half of ParEval's 60-problem OpenMP set to reach 80% power at this
effect size, which it did not before.

**Design sensitivity.** The trend design still gives the smaller p (0.318 vs
0.375) and uses all 20 problems rather than the 10 that survive pass@1's
0-vs-0 exclusion. The graded scale remains the least efficient of the three
(~398 problems needed) despite having headroom on all 20 — its larger
per-problem variance still outweighs the extra usable problems.

### Table 4a — why the trend test has so little to work on

Decomposition of the 20 per-problem pass@1 rows entering Page's L:

| Row pattern | Count |
|---|---|
| Identical across all three precisions | 15 / 20 |
| Any movement at all | 5 / 20 |
| Weakly monotonic in predicted direction | 17 / 20 |
| **Strictly monotonic** | **0 / 20** |

Unchanged from the uncorrected run. The headline "17/20 weakly monotonic" is
almost entirely tie-driven: 15 of those 17 are rows where all three
conditions are identical and which therefore carry no trend information.
**No problem is strictly monotonic in precision.** The informative *n* is
~5, not 20 — the real explanation for p = 0.32 at a nominal n = 20, and the
dominant power constraint on the design (see §6).

## Table 5 — grade-level transition matrix, Q8_0 → Q4_K_M (OpenMP)

Rounded mean grade per problem. Rows = Q8_0 level, columns = Q4_K_M level.

| Q8_0 ↓ / Q4_K_M → | fail | compiles | runs | racy | free |
|---|---|---|---|---|---|
| **fail** | 4 | 2 | 0 | 0 | 0 |
| **compiles** | 0 | 0 | 0 | 0 | 0 |
| **runs** | 1 | 3 | 3 | 1 | 0 |
| **racy** | 0 | 0 | 0 | 1 | 1 |
| **free** | 0 | 0 | 0 | 0 | 4 |

Identical to the uncorrected run. 8 of 20 problems change rounded grade
level: **4 up, 4 down**. Off-diagonal mass is balanced in both directions,
which is the mechanism behind the small effect size in Table 4.

## Table 6 — three-level trajectories, unrounded mean grade (OpenMP)

The 8 problems that changed rounded grade level in Table 5, at full resolution:

| Problem | Q8_0 | Q5_K_M | Q4_K_M | Q5_K_M position | Direction Q8→Q4 |
|---|---|---|---|---|---|
| 00_dense_la_lu_decomp | 2.20 | 2.30 | 1.10 | **outside range** (above Q8_0) | down |
| 08_fft_split_fft | 0.20 | 0.20 | 0.80 | identical to Q8_0 | **up** |
| 11_geometry_convex_hull_perimeter | 0.00 | 0.40 | 1.00 | strictly between | **up** |
| 34_scan_largest_contiguous_subarray_sum | 2.50 | 2.40 | 2.60 | **outside range** (below both) | **up** |
| 36_search_check_if_array_contains_value | 2.10 | 1.80 | 0.40 | strictly between | down |
| 41_sort_k-th_smallest_element | 2.20 | 1.60 | 1.40 | strictly between | down |
| 45_sparse_la_sparse_solve | 1.80 | 1.80 | 1.20 | identical to Q8_0 | down |
| 59_transform_map_function | 3.20 | 2.80 | 4.00 | **outside range** (below both) | **up** |

**Confirmed under the `MAX_TOKENS=1024` correction — not an artifact of the
truncated data.** Scored on rounded grade levels (Table 5's transition list),
all 8 of these problems appear to sit "on the line" between Q8_0 and Q4_K_M,
which reads as clean monotonic degradation with a cliff at Q4_K_M. That
pattern is a rounding artifact. At unrounded resolution the trajectories are
**3 strictly between, 2 identical to Q8_0, and 3 outside the Q8–Q4 range
entirely** — and 4 of the 8 moved *upward* under quantization. There is no
cliff, under either dataset.

## Table 7 — minimum detectable effect at n = 60 (full ParEval OpenMP set)

| Design | Quantity | MDE at 80% power, α = .05 |
|---|---|---|
| **Pairwise (Q8 vs Q4)** | mean per-problem pass@1 drop | **0.049** (Cohen's d = 0.361) |
| Trend (3 levels) | total Q4→Q8 pass@1 span | 0.031 (see caveat) |

Pairwise MDE inverts the n = ⌈(2.8/d)²⌉ heuristic on this pilot's observed
sd = 0.135. This is the number to use in §5/§6 — it lands almost exactly on
`config.MIN_INTERESTING_DELTA = 0.05`, i.e. the smallest effect the study
would consider interesting is right at the edge of what n=60 can resolve on
pass@1.

**The trend MDE is not load-bearing and should not be reported as a headline
number.** It was computed by Monte Carlo simulation with Gaussian noise,
which does not reproduce the heavy tie structure actually observed in the
data (Table 4a: 15/20 rows fully tied). Ties reduce Page's L's resolving
power (`rankdata` averages tied ranks), so 0.031 is optimistic. A bootstrap
resampling directly from the 20 observed problems would fix this, but the
trend design is no longer the one the study's conclusions rest on, so this
was not pursued — reported here only for completeness, with the caveat
attached.

## Table 8 — `MAX_TOKENS` sensitivity (historical; superseded by the 1024 rerun)

This table documents the confound described in §3.9 and the fix applied. It
is retained for the record; **Tables 1–7 above are the corrected, primary
results.** Source: `results_maxtok400/` (archived) vs `results/` (current).

Completions whose function brace never closed:

| Condition | MAX_TOKENS=400 | MAX_TOKENS=1024 |
|---|---|---|
| Q8_0 | 23 / 400 (100% compile_fail) | 6 / 400 |
| Q5_K_M | 18 / 400 (100% compile_fail) | 5 / 400 |
| Q4_K_M | 9 / 400 (100% compile_fail) | 3 / 400 |

OpenMP pass@1, before and after:

| Condition | MAX_TOKENS=400 | MAX_TOKENS=1024 (current) |
|---|---|---|
| Q8_0 | 0.345 | 0.350 |
| Q5_K_M | 0.330 | 0.330 |
| Q4_K_M | 0.330 | 0.330 |

The 400-token run under-counted the baseline specifically (it had the most
truncations), which biased the headline gap-change *against* the study's
hypothesis. The correction is small in absolute terms but moved every
downstream statistic in the same direction: larger effect size, smaller p,
lower power requirement (Table 4). Both datasets agree that no problem is
strictly monotonic in precision (Table 4a) and that the transition pattern is
not a cliff (Table 6) — the correction changed the confidence in the numbers,
not the substantive conclusion.

## Table 9 — secondary metrics (generation-level)

| Condition | Within-model self-consistency |
|---|---|
| Q8_0 | 0.537 |
| Q5_K_M | 0.525 |
| Q4_K_M | 0.532 |

Self-consistency = mean fraction of a problem's samples matching its most
common completion (1.0 = fully deterministic). **Cross-model divergence,
Q4_K_M vs Q8_0: 0.640** of same-seed sample pairs produced different code.

These are unchanged to 3 decimals from the uncorrected run — expected, since
generation is deterministic per seed/temperature and only the 50 (now 14)
completions that actually hit the token cap could have differed between the
two runs. This stability is a useful reproducibility check on the pipeline
itself, independent of the substantive finding.

The three conditions are indistinguishable on self-consistency, so the
hypothesis that quantization increases output entropy is **not supported**.
An earlier 5-problem validation run had shown an apparent gap (0.800 vs
0.700) that vanished at full scale — a small-*n* artifact, and a useful
illustration of why the pilot was run at n=20 rather than trusted at n=5.

The combination is the most interesting result in this pilot: the two models
write *different* code on nearly two-thirds of matched-seed samples while
being equally self-consistent and equally accurate. Quantization changes
**what** the model writes without changing **how reliably or how well** it
writes it, at this precision range. See §6.

---

## Table A1 — the 20 sampled problems (seed 42)

| # | Category | Problem |
|---|---|---|
| 1 | search | 36_search_check_if_array_contains_value |
| 2 | reduce | 29_reduce_sum_of_min_of_pairs |
| 3 | geometry | 12_geometry_smallest_triangle |
| 4 | sort | 41_sort_k-th_smallest_element |
| 5 | sparse_la | 49_sparse_la_sparse_lu_decomp |
| 6 | scan | 34_scan_largest_contiguous_subarray_sum |
| 7 | transform | 59_transform_map_function |
| 8 | graph | 18_graph_count_components |
| 9 | histogram | 22_histogram_count_quadrants |
| 10 | dense_la | 00_dense_la_lu_decomp |
| 11 | fft | 08_fft_split_fft |
| 12 | stencil | 52_stencil_1d_jacobi_3-point_stencil |
| 13 | search | 37_search_find_the_closest_number_to_pi |
| 14 | reduce | 28_reduce_smallest_odd_number |
| 15 | geometry | 11_geometry_convex_hull_perimeter |
| 16 | sort | 43_sort_sort_an_array_of_structs_by_key |
| 17 | sparse_la | 45_sparse_la_sparse_solve |
| 18 | scan | 33_scan_reverse_prefix_sum |
| 19 | transform | 57_transform_inverse_offset |
| 20 | graph | 16_graph_largest_component |

## Table A2 — per-problem mean grade, all 20 OpenMP problems

| Problem | Q8_0 | Q5_K_M | Q4_K_M | |
|---|---|---|---|---|
| 00_dense_la_lu_decomp | 2.20 | 2.30 | 1.10 | |
| 08_fft_split_fft | 0.20 | 0.20 | 0.80 | |
| 11_geometry_convex_hull_perimeter | 0.00 | 0.40 | 1.00 | |
| 12_geometry_smallest_triangle | 3.00 | 3.00 | 3.00 | flat |
| 16_graph_largest_component | 0.20 | 0.00 | 0.20 | |
| 18_graph_count_components | 2.00 | 2.00 | 2.00 | flat |
| 22_histogram_count_quadrants | 0.00 | 0.00 | 0.00 | flat |
| 28_reduce_smallest_odd_number | 4.00 | 4.00 | 4.00 | flat |
| 29_reduce_sum_of_min_of_pairs | 4.00 | 4.00 | 4.00 | flat |
| 33_scan_reverse_prefix_sum | 0.00 | 0.00 | 0.00 | flat |
| 34_scan_largest_contiguous_subarray_sum | 2.50 | 2.40 | 2.60 | |
| 36_search_check_if_array_contains_value | 2.10 | 1.80 | 0.40 | |
| 37_search_find_the_closest_number_to_pi | 2.00 | 2.00 | 2.00 | flat |
| 41_sort_k-th_smallest_element | 2.20 | 1.60 | 1.40 | |
| 43_sort_sort_an_array_of_structs_by_key | 2.00 | 2.00 | 2.00 | flat |
| 45_sparse_la_sparse_solve | 1.80 | 1.80 | 1.20 | |
| 49_sparse_la_sparse_lu_decomp | 0.00 | 0.00 | 0.00 | flat |
| 52_stencil_1d_jacobi_3-point_stencil | 4.00 | 4.00 | 4.00 | flat |
| 57_transform_inverse_offset | 4.00 | 4.00 | 4.00 | flat |
| 59_transform_map_function | 3.20 | 2.80 | 4.00 | |

**11 of 20 problems are identical across all three precisions** — and not
only at the extremes: of those 11, 4 are flat at grade 4.0, 1 at grade 3.0,
3 at grade 2.0 (consistently executes, consistently wrong), and 3 at grade
0.0. Saturation happens wherever a problem's difficulty relative to the model
lands, not just at ceiling/floor. `16_graph_largest_component` (0.20/0.00/0.20)
sits near the floor but is not exactly flat. The measurable signal lives in
the remaining ~9 problems. This is the subject of §6.
