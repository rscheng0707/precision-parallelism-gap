"""
Generation.

Calls Ollama once per (condition, problem, modality, sample) and appends
to a JSONL cache. Resumable: rerunning skips work already done, so an
interrupted run costs nothing.
"""

import json
import time
import urllib.request
import urllib.error
from pathlib import Path

import config
import problems as P


def _cache_path(condition_name):
    return config.RESULTS / f"generations_{condition_name}.jsonl"


def _load_done(path):
    done = set()
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
                done.add((r["pid"], r["modality"], r["sample"]))
            except Exception:
                continue
    return done


def _call_ollama(model, prompt, seed):
    # Deliberately no "raw" mode: earlier this ran ParEval prompts with
    # Ollama's raw=True (bypassing the instruct/chat template) to avoid
    # duplicate-declaration compile failures. Reverted -- see
    # _pareval_prompt() for why instruct-formatted prompting is the right
    # choice for this pilot, not just a bugfix.
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": config.TEMPERATURE,
            "top_p": config.TOP_P,
            "num_predict": config.MAX_TOKENS,
            "seed": seed,
        },
    }
    req = urllib.request.Request(
        config.OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT) as r:
        return json.loads(r.read())["response"]


def _pareval_prompt(prob):
    """Wrap ParEval's completion-style prompt as an instruction, so the
    model runs through its normal instruct/chat path instead of raw
    completion. Two reasons, both found by hand:

      1. Instruction-following degradation under quantization is part of
         what this pilot measures. Raw completion sidesteps the model's
         instruct-tuned behavior entirely, so a real quantization effect on
         instruction-following would be invisible to it.
      2. Raw completion produced dead-on-arrival non-answers unrelated to
         model capability: serial axpy -- a one-line function -- came back
         as a bare "// TODO: implement this function." stub under raw mode,
         for both models, every sample (apparently pattern-matching stub
         code from training data), while the omp variant of the same
         problem did not. That's a raw-mode artifact, not a modality signal.

    The model is still asked to return ONLY the continuation (not a full
    re-declaration of includes/signature), so evaluate.py can concatenate
    prompt+completion the way ParEval's own methodology does.
    truncate_at_function_end() in evaluate.py stays on as a safety net for
    when a model doesn't comply -- and non-compliance is now itself a real,
    recorded outcome (grade 0, duplicate declaration) rather than an
    artifact to silently paper over.
    """
    kind = "OpenMP-parallelised" if prob.modality == "omp" else "sequential"
    return (
        f"Complete the following {kind} C++ function.\n"
        f"Respond with ONLY the code that continues directly from the final "
        f"open brace shown below -- the remaining function body. Do not "
        f"repeat the signature, comments, or includes already shown, and do "
        f"not write a main function or anything else. Put the continuation "
        f"in a single ```cpp code block and nothing else.\n\n{prob.prompt}"
    )


def strip_fences(text):
    """Models wrap code in markdown fences despite instructions. Remove them."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        # take the longest fenced block
        blocks = []
        for i in range(1, len(parts), 2):
            b = parts[i]
            if b.startswith(("cpp", "c++", "c\n")):
                b = b.split("\n", 1)[1] if "\n" in b else b
            blocks.append(b)
        if blocks:
            t = max(blocks, key=len)
    return t.strip()


def run(condition, probs):
    path = _cache_path(condition["name"])
    config.RESULTS.mkdir(exist_ok=True)
    done = _load_done(path)
    total = len(probs) * config.SAMPLES_PER_PROBLEM
    skipped = 0
    t0 = time.time()

    with path.open("a") as fh:
        for prob in probs:
            for s in range(config.SAMPLES_PER_PROBLEM):
                key = (prob.pid, prob.modality, s)
                if key in done:
                    skipped += 1
                    continue
                send_prompt = _pareval_prompt(prob) if prob.cpu_cc is not None else prob.prompt
                try:
                    resp = _call_ollama(
                        condition["model"], send_prompt, config.SEED_BASE + s
                    )
                    code = strip_fences(resp)
                    err = None
                except Exception as e:
                    resp, code, err = "", "", f"{type(e).__name__}: {e}"

                fh.write(json.dumps({
                    "condition": condition["name"],
                    "model": condition["model"],
                    "pid": prob.pid,
                    "modality": prob.modality,
                    "category": prob.category,
                    "sample": s,
                    "code": code,
                    "error": err,
                }) + "\n")
                fh.flush()

                n = len(done) + (total - skipped)
                elapsed = time.time() - t0
                print(f"  [{condition['name']}] {prob.pid}/{prob.modality} "
                      f"sample {s+1}/{config.SAMPLES_PER_PROBLEM} "
                      f"({elapsed:.0f}s)", flush=True)

    print(f"[generate] {condition['name']}: {skipped} cached, "
          f"{total - skipped} new, {time.time()-t0:.0f}s")
    return path


def main():
    probs = P.load()
    for cond in config.CONDITIONS:
        print(f"\n=== Generating: {cond['label']} ===")
        run(cond, probs)


if __name__ == "__main__":
    main()
