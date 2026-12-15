# Data

`results/` holds the run records written by the harness:

- `generations_<condition>.jsonl`: one row per completion, with fields
  `condition`, `model`, `pid`, `modality`, `category`, `sample` and `code`
  (the completion after markdown fences were stripped), plus `error` if the
  call failed. The model's raw response text was not stored.
- `evaluations.jsonl`: one row per completion from `evaluate.py`, with its
  graded outcome (`grade`, 0–4) and a diagnostic `detail` message.

Conditions: `q8_0`, `q5_k_m`, `q4_k_m`. 20 problems × 2 modalities × 10
samples per condition = 1,200 completions in total.

These records come from the corrected run at a 1,024-token budget (paper
Sect. 7). Records from the earlier 400-token run are not included.
