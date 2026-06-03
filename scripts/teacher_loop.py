"""Generate-check-revise loop: the deterministic syllable checker steers the
teacher until the haiku hits 5-7-5 (or we hit the revision cap).

Run: modal run scripts/teacher_loop.py

Per row: the teacher drafts a haiku; is_valid_haiku (shipped into the container)
scores each line; the failing lines and their real counts are fed back for a
surgical revision (keep the correct lines, fix the broken ones). Greedy decoding;
progress comes from the changing counts each round, not randomness. If a row does
not converge within the cap, we keep its closest attempt and flag it.

Reads data/probe_set.json, writes data/teacher_loop.json.
"""
import json

import modal

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROBE_IN = "data/probe_set.json"
PROBE_OUT = "data/teacher_loop.json"
MAX_REVISIONS = 3
TARGETS = [5, 7, 5]

SYSTEM_PROMPT = """You are an expert Python code reviewer. You will be given a code diff (before and after) and a human reviewer's comment about it. Distill that reviewer's comment into a haiku: three lines of 5, 7, and 5 syllables, in English.

Rules:
- Preserve the specific issue the reviewer raised. Point at the same problem, not a generic observation and not a new issue you noticed.
- Use the diff only as context to understand the comment. Do not invent problems that are not in the comment.
- You may include at most one code identifier (a variable, function, or API name), wrapped in `backticks`, and only if naming it keeps the issue specific.
- Aim for the 5-7-5 form, but prioritize keeping the issue intact over hitting the exact syllable count.
- Output only the three lines of the haiku. Nothing else."""

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers>=4.51.0", "accelerate", "huggingface_hub",
        "pyphen", "wordfreq",
    )
    .add_local_python_source("harness")
)
cache = modal.Volume.from_name("lgtm-575-hf-cache", create_if_missing=True)
app = modal.App("lgtm-575-teacher-loop")


def _user_msg(row):
    diff = row.get("diff_context") or (
        f"Before:\n{row.get('before_code', '')}\n\nAfter:\n{row.get('after_code', '')}"
    )
    return f"Code diff:\n{diff}\n\nReviewer comment:\n{row['reviewer_comment']}"


def _revise_msg(haiku, result):
    lines = [ln for ln in haiku.splitlines() if ln.strip()]
    if len(lines) != 3:
        return (
            f"That had {len(lines)} lines. A haiku is exactly three lines of 5, 7, "
            "and 5 syllables. Rewrite it as three lines, same issue. Output only "
            "the three lines."
        )
    detail = []
    for idx, line in enumerate(lines):
        count = result.counts[idx]
        target = TARGETS[idx]
        status = "correct, keep it" if count == target else f"needs {target}"
        detail.append(f'Line {idx + 1}: "{line}" = {count} syllables ({status})')
    return (
        "That is not 5-7-5. Here is each line's actual syllable count:\n"
        + "\n".join(detail)
        + "\n\nRevise so the lines are 5, 7, and 5 syllables. Keep any line that is "
        "already correct. Keep the same issue. Output only the three lines."
    )


@app.function(
    gpu="A100-80GB",
    image=image,
    volumes={"/cache": cache},
    timeout=3600,
)
def run_loop(rows, max_revisions=MAX_REVISIONS):
    import os

    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from harness.syllables import is_valid_haiku

    print(f"loading {MODEL} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto")
    cache.commit()
    print("model loaded; running the loop ...", flush=True)

    def generate(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        gen = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        return tok.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def score(haiku):
        # distance from valid: 0 means perfect 5-7-5; wrong line count is worst.
        counts = is_valid_haiku(haiku).counts
        if len(counts) != 3:
            return 999
        return sum(abs(c - t) for c, t in zip(counts, TARGETS))

    out = []
    for i, row in enumerate(rows, 1):
        print(f"\n[{i}/{len(rows)}] {row['comment_type']} :: {row['repo_name'].split('/')[-1]}", flush=True)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_msg(row)},
        ]
        haiku = generate(messages)
        result = is_valid_haiku(haiku)
        history = [haiku]
        print(f"  draft  counts={result.counts}{'  OK' if result.valid else ''}", flush=True)

        it = 0
        while not result.valid and it < max_revisions:
            messages.append({"role": "assistant", "content": haiku})
            messages.append({"role": "user", "content": _revise_msg(haiku, result)})
            haiku = generate(messages)
            result = is_valid_haiku(haiku)
            history.append(haiku)
            it += 1
            print(f"  rev {it}  counts={result.counts}{'  OK' if result.valid else ''}", flush=True)

        if not result.valid:
            haiku = min(history, key=score)
            result = is_valid_haiku(haiku)
            print(f"  best   counts={result.counts} (did not converge)", flush=True)

        for ln in haiku.splitlines():
            if ln.strip():
                print(f"    {ln}", flush=True)
        out.append({
            **row,
            "haiku": haiku,
            "converged": bool(result.valid),
            "iterations": it,
            "counts": result.counts,
        })
    return out


@app.local_entrypoint()
def main():
    with open(PROBE_IN) as f:
        rows = json.load(f)
    print(f"running the loop over {len(rows)} rows (cap {MAX_REVISIONS} revisions each) ...")
    results = run_loop.remote(rows)
    with open(PROBE_OUT, "w") as f:
        json.dump(results, f, indent=2)
    n_ok = sum(1 for r in results if r["converged"])
    print(f"\nwrote {len(results)} to {PROBE_OUT}; {n_ok}/{len(results)} converged to valid 5-7-5")
