# §5 Statistical power and minimum detectable effect

## 5.1 What this pilot can and cannot conclude

At n=20 problems, neither the pairwise Q8_0-vs-Q4_K_M comparison nor the
three-level trend test reaches significance (§4 Table 4). That is expected at
pilot scale and is not, by itself, evidence of no effect — it is evidence
that this design, at this n, cannot distinguish the observed effect size from
noise. The question this section answers is what n=60 (ParEval's full
OpenMP problem set) *could* resolve, so the study states a bound rather than
an absence.

## 5.2 Minimum detectable effect, pairwise design

Using this pilot's observed variability (sd = 0.135 of the per-problem
pass@1 drop, Table 4) and the same n ≈ (2.8/d)² heuristic used elsewhere in
this analysis, inverted to solve for the smallest detectable effect at a
fixed n:

- Smallest detectable Cohen's d at n=60, 80% power, α=.05: **0.361**
- Smallest detectable mean per-problem pass@1 drop: **0.049**

This is the number to carry into the paper. It lands almost exactly on
`config.MIN_INTERESTING_DELTA = 0.05` — the threshold the pilot's own decision
rule already treats as the smallest effect worth caring about. In other
words: **at full ParEval scale, this design is only just barely capable of
detecting an effect as large as the one the study would consider interesting
if it existed.** A true effect smaller than that would likely go undetected
even with every OpenMP problem ParEval provides, on pass@1 alone.

## 5.3 Trend design — reported for completeness, not load-bearing

A Monte Carlo estimate of the trend design's MDE at n=60 (calibrated on this
pilot's observed between-problem and residual variance, simulated directly
against `scipy.stats.page_trend_test`) gave a total Q4→Q8 span of 0.031 —
nominally more sensitive than the pairwise bound above.

**This number should not be quoted as a result.** The simulation's noise
model is a continuous Gaussian, and the actual data is dominated by exact
ties (15 of 20 problems identical across all three precisions, Table 4a).
Ties reduce Page's L's resolving power because tied observations are
rank-averaged rather than ordered, so a noise model that never produces ties
is systematically optimistic about the test's power. The correct fix — a
bootstrap resampling directly from the 20 observed problems, which would
preserve the real tie structure — was not built, on the reasoning that the
trend design is no longer central to this study's conclusions (§6): the
dominant constraint on power is not which test statistic is used, but how few
of the 20 problems carry any information at all. Refining a test's MDE by
better modeling noise does not address a shortage of informative problems.

## 5.4 What would change this

The MDE in §5.2 is a property of the *design*, not a permanent ceiling.
Two levers, in order of expected leverage:

1. **More samples per problem.** Increasing `SAMPLES_PER_PROBLEM` reduces
   per-problem rate noise directly and would sharpen the pass@1 estimates
   that currently drive the 15/20 tie rate — some of those ties are likely
   real (a problem the model always gets right or always gets wrong) and some
   are sampling noise at n=10 that would resolve with more samples.
2. **The full 60-problem set**, which is already accounted for in the n=60
   MDE above, but only helps if the *additional* 40 problems are not equally
   as bimodal as the 20 sampled here (§6). If ParEval's difficulty
   distribution is stable across its full problem set, scaling n alone will
   not fix the informative-n shortfall — it will just add more all-pass and
   all-fail problems in roughly the same proportion.
