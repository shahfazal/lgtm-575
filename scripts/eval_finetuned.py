"""Fine-tuned eval: generate haikus from base Gemma 4 + the LoRA adapter on the
held-out 100. The fine-tuned side of the base-vs-fine-tune comparison; uses the
identical locked prompt and greedy decoding as the base floor (bench-drop), so
score.py on this output is directly comparable to the floor.

Run: modal run scripts/eval_finetuned.py
Reads the adapter from /cache/lora-adapter (saved by train_sft.py).
Writes data/finetuned_haikus.json.
"""
import json

import modal

MODEL = "google/gemma-4-E4B-it"
ADAPTER = "/cache/lora-adapter"
IN = "data/heldout_set.json"
OUT = "data/finetuned_haikus.json"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers>=4.57.0", "accelerate", "peft", "huggingface_hub",
        "pillow", "pyphen", "wordfreq",
    )
    .add_local_python_source("harness")
)
cache = modal.Volume.from_name("lgtm-575-hf-cache", create_if_missing=True)
app = modal.App("lgtm-575-eval-finetuned")


@app.function(
    gpu="A100-80GB", image=image, volumes={"/cache": cache}, timeout=3600,
    secrets=[modal.Secret.from_dotenv()],
)
def run(rows):
    import os

    os.environ["HF_HOME"] = "/cache"
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from harness.prompts import (
        DO_SAMPLE, MAX_NEW_TOKENS, STUDENT_SYSTEM_PROMPT, build_user_message,
    )

    print(f"loading {MODEL} + adapter {ADAPTER} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    print("model + adapter loaded; generating fine-tuned haikus ...", flush=True)

    def generate(row):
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
    print(f"running fine-tuned Gemma over {len(rows)} held-out rows ...")
    results = run.remote(rows)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {len(results)} to {OUT}")
