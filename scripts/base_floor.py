"""Base-model floor: run BASE Gemma 4 E4B through the held-out 100 and
capture its haikus. Observe-first: these numbers are the floor the fine-tune
must beat, so this runs BEFORE any training. Uses the locked shared prompt
(harness.prompts), greedy decoding, identical to the eventual fine-tuned eval
(bench-drop discipline). Scoring is done afterward, locally, with the judges.

Run (smoke, 3 rows):  modal run scripts/base_floor.py --limit 3
Run (full 100):       modal run scripts/base_floor.py
Writes data/base_floor_haikus.json (base haikus plus the source fields needed
to score relevance and category).
"""
import json

import modal

MODEL = "google/gemma-4-E4B-it"
IN = "data/heldout_set.json"
OUT = "data/base_floor_haikus.json"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers>=4.57.0", "accelerate", "huggingface_hub",
        "pillow",  # Gemma 4's processor is multimodal; needs PIL even text-only
        "pyphen", "wordfreq",
    )
    .add_local_python_source("harness")
)
cache = modal.Volume.from_name("lgtm-575-hf-cache", create_if_missing=True)
app = modal.App("lgtm-575-base-floor")


@app.function(
    gpu="A100-80GB", image=image, volumes={"/cache": cache}, timeout=3600,
    secrets=[modal.Secret.from_dotenv()],  # HF_TOKEN for the gated Gemma weights
)
def run(rows):
    import os

    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from harness.prompts import (
        DO_SAMPLE, MAX_NEW_TOKENS, STUDENT_SYSTEM_PROMPT, build_user_message,
    )

    print(f"loading {MODEL} ...", flush=True)
    # Text-only path: the tokenizer carries the chat template; we skip the
    # multimodal processor entirely (it pulls an image stack we don't need).
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="auto"
    )
    cache.commit()
    print("model loaded; generating base haikus ...", flush=True)

    def generate(row):
        # Gemma may not accept a separate system role; fold it into the user turn.
        user = STUDENT_SYSTEM_PROMPT + "\n\n" + build_user_message(row)
        messages = [{"role": "user", "content": user}]
        text = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = tok(text, return_tensors="pt").to(model.device)
        n = inputs.input_ids.shape[1]
        gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        return tok.decode(gen[0][n:], skip_special_tokens=True).strip()

    out = []
    for i, row in enumerate(rows, 1):
        haiku = generate(row)
        out.append({**row, "haiku": haiku})
        print(f"\n[{i}/{len(rows)}] {row['comment_type']} :: "
              f"{row['repo_name'].split('/')[-1]}", flush=True)
        for ln in haiku.splitlines():
            if ln.strip():
                print(f"    {ln}", flush=True)
    return out


@app.local_entrypoint()
def main(limit: int = 0):
    rows = json.load(open(IN))
    if limit:
        rows = rows[:limit]
    print(f"running base Gemma over {len(rows)} held-out rows ...")
    results = run.remote(rows)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {len(results)} to {OUT}")
