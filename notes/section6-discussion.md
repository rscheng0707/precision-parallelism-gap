# §6 Discussion

## 6.1 The central finding is not about Q8_0 vs Q4_K_M — it's about the instrument

The pilot was designed to answer whether quantizing Qwen2.5-Coder-7B from
Q8_0 to Q4_K_M measurably degrades OpenMP generation. At n=20 problems, it
cannot answer that question either way (§4, §5). But the reason it cannot is
itself a finding, and a more general one than the model comparison it was
built to make.

**Table A2's per-problem grades are saturated, not distributed — and not
purely bimodal.** 11 of 20 problems (55%) show *zero* variation across all
three precision levels at the resolution of mean grade. Where those 11 sit is
worth being precise about, because it's not just ceiling and floor:

| Shared grade (all 3 conditions identical) | Count | Problems |
|---|---|---|
| 4.0 (race_free, every sample) | 4 | `28_reduce_smallest_odd_number`, `29_reduce_sum_of_min_of_pairs`, `52_stencil_1d_jacobi_3-point_stencil`, `57_transform_inverse_offset` |
| 3.0 (correct_racy, every sample) | 1 | `12_geometry_smallest_triangle` |
| 2.0 (runs, consistently wrong) | 3 | `18_graph_count_components`, `37_search_find_the_closest_number_to_pi`, `43_sort_sort_an_array_of_structs_by_key` |
| 0.0 (compile_fail or worse, every sample) | 3 | `22_histogram_count_quadrants`, `33_scan_reverse_prefix_sum`, `49_sparse_la_sparse_lu_decomp` |

So the saturation isn't only "trivial" vs "impossible" — 3 of the 11 flat
problems are stuck at a *middling* failure mode (consistently executes,
consistently produces the wrong answer) that all three precisions reproduce
identically. (`16_graph_largest_component`, at 0.20/0.00/0.20, sits near the
floor but is not exactly flat and is not counted above.) If anything this
strengthens the underlying point rather than weakening it: saturation happens
at whatever outcome a problem's difficulty relative to the model lands on,
not just at the extremes, and it swamps the quantization perturbation either
way.

That leaves roughly **9 problems carrying any information about the
precision effect at all**, and of those, only 8 actually changed rounded
grade level between Q8_0 and Q4_K_M (§4 Table 5) — and 0 of those 8 changed
*monotonically* through Q5_K_M (§4 Table 6). The informative-n for this
design is closer to **5 than to 20**: the count of problems that moved in a
way consistent with a real precision effect, once ties and non-monotonic
bounces are excluded.

## 6.2 This is a structural property of pass@1 benchmarking, not a defect of this pilot

This saturation is not a sampling artifact of the stratified 20-problem draw.
It is what pass@1 looks like whenever a model's competence on a problem is
much larger or much smaller than the difficulty of the problem: the binary
outcome saturates at 0 or 1 regardless of precision, because the
quantization-induced perturbation is small relative to the gap between
"trivial for this model" and "impossible for this model." (The graded scale
can in principle saturate at an intermediate grade too, as §6.1's grade-2.0
cluster shows — the model reliably reaches "executes" and reliably fails to
go further, for reasons unrelated to precision.) Precision effects, if they
exist, can only be *observed* on the subset of problems sitting near the
model's actual competence boundary — and that subset is a minority of any
fixed problem set, by construction.

This generalizes beyond this study. Any pass@1-based evaluation of
quantization (or any other small perturbation to model quality) on a fixed
problem set inherits the same ceiling: the achievable resolution is capped by
how many of the benchmarked problems happen to sit near the boundary, not by
sample count or problem count alone. §5.2's finding that n=60 can only just
barely resolve `MIN_INTERESTING_DELTA` is a direct consequence — adding more
problems from the same distribution adds more ceiling/floor cases in
proportion, not more boundary cases.

## 6.3 Quantization changes the output without changing the outcome

Table 9 is the sharpest positive result in this pilot, and it did not require
significance to be informative. Q4_K_M and Q8_0:

- produce **different code on 64% of matched-seed samples** (identical
  prompt, identical seed, identical sampling parameters — the only thing that
  differs is the weights), yet
- are **statistically indistinguishable on within-model self-consistency**
  (0.537 vs 0.532 — quantization is not making the model more erratic), and
- are **statistically indistinguishable on pass@1 and mean grade** (§4).

Put together: quantization from 8-bit to 4-bit measurably changes *what* the
model writes on most problems, without measurably changing *how reliably* or
*how well* it writes it, at least at this sample size and in this precision
range. This is a more precise and more defensible claim than "no effect
found" — it locates the effect (token-level output) and rules it out at the
two levels (correctness, consistency) the study was actually built to
detect.

An earlier 5-problem validation run had suggested Q4_K_M might be *less*
self-consistent than Q8_0 (0.700 vs 0.800) — a plausible-sounding
"quantization increases entropy" story that vanished entirely at n=20
(0.532 vs 0.537). That reversal is worth keeping in view when interpreting
any of this pilot's own n=20 numbers: the same mechanism that dissolved a
5-problem effect could be inflating or deflating a 20-problem one that looks
solid but isn't.

## 6.4 What would actually move this forward

Given §6.1–6.3, the highest-leverage next step is not more precision levels
(explicitly out of scope, §3.1) and is probably not more samples per problem
either — §4 Table 4a shows the constraint is *which* problems carry
information, not how precisely each problem's rate is estimated. Two
directions follow directly:

1. **Deliberately oversample the boundary.** Rather than (or in addition to)
   a stratified-by-category draw, select problems using a pilot-informed
   difficulty filter — run the baseline model once cheaply across all 60
   problems, keep only those landing away from the 0/4 and 4/4 extremes,
   and build the full-scale sample from that subset. This directly targets
   the ~45% of problems that carry information instead of diluting the
   sample with ceiling/floor cases.
2. **Resolve race detection (§3.6) and use the graded scale as intended.**
   Right now `PASS_THRESHOLD=3` folds `correct_racy` into "pass" specifically
   because the detector is not trustworthy. If Archer (or an
   TSan-support-enabled LLVM `libomp` build) fixes that, grade 3 vs 4 becomes
   a real, additional axis of variation on problems that currently register
   as flat "pass" under pass@1 — which is exactly the kind of resolution
   §6.2 says this design is short of.

Both are cheaper than scaling n to 60 on the current sampling strategy, and
either one addresses the actual bottleneck this pilot identified rather than
its symptom.
