"""Generate-check-revise loop v2: relevance-aware.

v1 fixed syllables but eroded relevance (Finding 3). v2 adds a second
deterministic check: a revision is accepted only when it is valid 5-7-5 AND has
not drifted from the source review (cosine relevance has not dropped more than
RELEVANCE_TOL below the draft). Two deterministic checkers now steer the model,
on form and on meaning. The syllable checker and the embedding model both run
in-container next to the teacher.

Run (probe, 20 rows):  modal run scripts/teacher_loop_v2.py
Run (full pass, 200):  modal run scripts/teacher_loop_v2.py \
                           --in-path data/train_pool.json \
                           --out-path data/train_pool_haikus.json
Defaults read data/probe_set.json and write data/teacher_loop_v2.json.
"""
import json
from collections import Counter

import modal

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROBE_IN = "data/probe_set.json"
OUT = "data/teacher_loop_v2.json"
MAX_REVISIONS = 4
TARGETS = [5, 7, 5]
RELEVANCE_TOL = 0.05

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
        "pyphen", "wordfreq", "sentence-transformers",
    )
    .add_local_python_source("harness")
)
cache = modal.Volume.from_name("lgtm-575-hf-cache", create_if_missing=True)
app = modal.App("lgtm-575-teacher-loop-v2")


def _user_msg(row):
    diff = row.get("diff_context") or (
        f"Before:\n{row.get('before_code', '')}\n\nAfter:\n{row.get('after_code', '')}"
    )
    return f"Code diff:\n{diff}\n\nReviewer comment:\n{row['reviewer_comment']}"


def _syllable_feedback(haiku, result):
    lines = [ln for ln in haiku.splitlines() if ln.strip()]
    if len(lines) != 3:
        return (f"That had {len(lines)} lines. A haiku is exactly three lines of "
                "5, 7, and 5 syllables.")
    detail = []
    for idx, line in enumerate(lines):
        count, target = result.counts[idx], TARGETS[idx]
        status = "correct, keep it" if count == target else f"needs {target}"
        detail.append(f'Line {idx + 1}: "{line}" = {count} syllables ({status})')
    return ("That is not 5-7-5. Here is each line's actual syllable count:\n"
            + "\n".join(detail) + "\nKeep any line already correct.")


def _revise_msg(haiku, result, drifted, review):
    parts = []
    if not result.valid:
        parts.append(_syllable_feedback(haiku, result))
    if drifted:
        parts.append("You have also drifted from the original issue. Stay faithful "
                     "to this reviewer comment and keep its specific terms and "
                     "identifiers:\n" + review)
    parts.append("Revise the haiku. Keep the same issue. Output only the three lines.")
    return "\n\n".join(parts)


def _form_distance(counts):
    """Total syllables away from 5-7-5; large when not exactly three lines.

    Used to break ties WITHIN a tier: among equally-faithful candidates, the
    one closest to 5-7-5 is cheapest for a human to trim, so it is preferred
    over a more-relevant but more-distorted one. A 0.02 relevance edge is noise;
    a three-syllable surgery versus a one-syllable trim is real curation labor.
    """
    if len(counts) != 3:
        return 99
    return sum(abs(c - t) for c, t in zip(counts, TARGETS))


# timeout headroom for the 200-row full pass (~36 min expected; 90 min cap so a
# slow run is not killed mid-pass and the whole spend lost).
@app.function(gpu="A100-80GB", image=image, volumes={"/cache": cache}, timeout=5400)
def run_loop(rows, max_revisions=MAX_REVISIONS):
    import os

    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from harness.overlap import similarity
    from harness.syllables import is_valid_haiku

    print(f"loading {MODEL} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto")
    cache.commit()
    print("model loaded; running relevance-aware loop ...", flush=True)

    def generate(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        gen = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        return tok.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def tier(valid, rel, rel0):
        not_drifted = rel >= rel0 - RELEVANCE_TOL
        if valid and not_drifted:
            return 3  # ideal: valid 5-7-5 and faithful
        if not_drifted:
            return 2  # faithful, form not yet fixed (a human trims it); beats any drift
        if valid:
            return 1  # valid but drifted: bad training data, last resort
        return 0      # drifted and invalid

    TAG = {3: "ideal", 2: "faithful", 1: "drifted-valid", 0: "drifted-invalid"}
    out = []
    for i, row in enumerate(rows, 1):
        review = row["reviewer_comment"]
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_msg(row)},
        ]
        haiku = generate(messages)
        result = is_valid_haiku(haiku)
        rel = similarity(haiku, review)
        rel0 = rel  # the draft sets the relevance bar

        # selection key: (tier, then closest-to-5-7-5, then most relevant). The
        # form-distance term only bites within a tier (valid candidates are all
        # distance 0), so it leaves the faithfulness-beats-form ordering intact
        # and just stops a worse-form candidate from winning on a noise-level
        # relevance edge.
        best_score = (tier(result.valid, rel, rel0), -_form_distance(result.counts), rel)
        best = {"haiku": haiku, "valid": result.valid, "relevance": rel, "counts": result.counts}
        print(f"\n[{i}/{len(rows)}] {row['comment_type']} :: {row['repo_name'].split('/')[-1]}", flush=True)
        print(f"  draft  counts={result.counts} rel={rel:.2f}", flush=True)

        it = 0
        while it < max_revisions and best_score[0] < 3:
            drifted = rel < rel0 - RELEVANCE_TOL
            messages.append({"role": "assistant", "content": haiku})
            messages.append({"role": "user", "content": _revise_msg(haiku, result, drifted, review)})
            haiku = generate(messages)
            result = is_valid_haiku(haiku)
            rel = similarity(haiku, review)
            it += 1
            score = (tier(result.valid, rel, rel0), -_form_distance(result.counts), rel)
            if score > best_score:
                best_score = score
                best = {"haiku": haiku, "valid": result.valid, "relevance": rel, "counts": result.counts}
            print(f"  rev {it}  counts={result.counts} rel={rel:.2f}  [{TAG[score[0]]}]", flush=True)

        out.append({
            **row,
            **best,
            "draft_relevance": rel0,
            "tier": {3: "ideal", 2: "faithful", 1: "drifted_valid", 0: "drifted_invalid"}[best_score[0]],
            "iterations": it,
        })
        print(f"  kept   counts={best['counts']} rel={best['relevance']:.2f}  "
              f"[{TAG[best_score[0]]}]", flush=True)
        for ln in best["haiku"].splitlines():
            if ln.strip():
                print(f"    {ln}", flush=True)
    return out


@app.local_entrypoint()
def main(in_path: str = PROBE_IN, out_path: str = OUT):
    with open(in_path) as f:
        rows = json.load(f)
    print(f"running the relevance-aware loop over {len(rows)} rows ...")
    results = run_loop.remote(rows)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    n_valid = sum(1 for r in results if r["valid"])
    tiers = Counter(r["tier"] for r in results)
    print(f"\nwrote {len(results)} to {out_path}")
    print(f"  valid 5-7-5: {n_valid}/{len(results)}")
    print(f"  tiers: {dict(tiers)}")
