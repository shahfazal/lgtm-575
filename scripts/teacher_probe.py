"""Teacher probe: run Qwen3-30B-A3B-Instruct-2507 on the 20-row probe set,
turning each reviewer comment into a haiku candidate, for hand-judging against
the D-008 drop-rate gate.

Run: modal run scripts/teacher_probe.py

Reads data/probe_set.json (local), generates on a Modal A100-80GB, writes
data/teacher_probe.json (local) with (review, haiku) pairs. Greedy decoding so
the output is reproducible. One-shot: no persistent endpoint, no heartbeat.
"""
import json

import modal

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROBE_IN = "data/probe_set.json"
PROBE_OUT = "data/teacher_probe.json"

SYSTEM_PROMPT = """You are an expert Python code reviewer. You will be given a code diff (before and after) and a human reviewer's comment about it. Distill that reviewer's comment into a haiku: three lines of 5, 7, and 5 syllables, in English.

Rules:
- Preserve the specific issue the reviewer raised. Point at the same problem, not a generic observation and not a new issue you noticed.
- Use the diff only as context to understand the comment. Do not invent problems that are not in the comment.
- You may include at most one code identifier (a variable, function, or API name), wrapped in `backticks`, and only if naming it keeps the issue specific.
- Aim for the 5-7-5 form, but prioritize keeping the issue intact over hitting the exact syllable count.
- Output only the three lines of the haiku. Nothing else."""

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers>=4.51.0", "accelerate", "huggingface_hub")
)
cache = modal.Volume.from_name("lgtm-575-hf-cache", create_if_missing=True)
app = modal.App("lgtm-575-teacher")


def _user_msg(row):
    diff = row.get("diff_context") or (
        f"Before:\n{row.get('before_code', '')}\n\nAfter:\n{row.get('after_code', '')}"
    )
    return f"Code diff:\n{diff}\n\nReviewer comment:\n{row['reviewer_comment']}"


@app.function(
    gpu="A100-80GB",
    image=image,
    volumes={"/cache": cache},
    timeout=3600,
    secrets=[modal.Secret.from_dotenv()],  # HF_TOKEN from .env (gitignored)
)
def generate_haikus(rows):
    import os

    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading {MODEL} (first run downloads ~60GB to the cache volume) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="auto"
    )
    cache.commit()  # persist downloaded weights so later runs skip the download
    print("model loaded; generating ...", flush=True)

    out = []
    for i, row in enumerate(rows, 1):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_msg(row)},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        gen = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        haiku = tok.decode(
            gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        print(f"\n[{i}/{len(rows)}] {row['comment_type']} :: {row['repo_name']}", flush=True)
        print(haiku, flush=True)
        out.append({**row, "haiku": haiku})
    return out


@app.local_entrypoint()
def main():
    with open(PROBE_IN) as f:
        rows = json.load(f)
    print(f"sending {len(rows)} rows to the teacher ...")
    results = generate_haikus.remote(rows)
    with open(PROBE_OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {len(results)} haiku candidates to {PROBE_OUT}")
