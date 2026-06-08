"""LoRA SFT of Gemma 4 E4B on the curated training pairs.

LoRA (not full fine-tune): 113 examples on a 4B model would memorize. Trains the
student to produce a curated haiku review from the diff alone, using the locked
shared prompt (harness.prompts) so the training format matches the eval format.
The held-out 100 is NOT touched here; it is the eval set.

Run (smoke, 4 rows / 1 epoch):  modal run scripts/train_sft.py --limit 4 --epochs 1
Run (full):                     modal run scripts/train_sft.py
Saves the LoRA adapter to the Volume at /cache/lora-adapter.
"""
import json

import modal

MODEL = "google/gemma-4-E4B-it"
TRAIN = "data/training_set.json"
ADAPTER_DIR = "/cache/lora-adapter"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers>=4.57.0", "accelerate", "peft", "trl",
        "datasets", "pillow", "huggingface_hub", "wandb",
    )
    .add_local_python_source("harness")
)
cache = modal.Volume.from_name("lgtm-575-hf-cache", create_if_missing=True)
app = modal.App("lgtm-575-sft")


@app.function(
    gpu="A100-80GB", image=image, volumes={"/cache": cache}, timeout=3600,
    secrets=[modal.Secret.from_dotenv()],
)
def train(rows, epochs=3, use_wandb=False):
    import os

    os.environ["HF_HOME"] = "/cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if use_wandb:
        os.environ["WANDB_PROJECT"] = "lgtm-575"  # WANDB_API_KEY comes via the dotenv secret
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForImageTextToText, AutoTokenizer, DataCollatorForSeq2Seq,
        Trainer, TrainingArguments,
    )

    from harness.prompts import STUDENT_SYSTEM_PROMPT, build_user_message

    print(f"loading {MODEL} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="auto"
    )

    # Manual completion-only masking (Gemma 4's chat template has no generation
    # markers, so trl can't auto-mask). Tokenize the prompt (through the model
    # turn opener) and the full sequence; label = -100 on the prompt prefix, the
    # haiku tokens after. Loss is computed on the haiku only.
    MAX_LEN = 1536

    def tokenize_example(row):
        user = STUDENT_SYSTEM_PROMPT + "\n\n" + build_user_message(row)
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": user}],
            add_generation_prompt=True, tokenize=False,
        )
        full_text = tok.apply_chat_template(
            [{"role": "user", "content": user},
             {"role": "assistant", "content": row["haiku"]}],
            add_generation_prompt=False, tokenize=False,
        )
        # tokenize the rendered text to plain int lists (the template already
        # carries the special tokens, so add_special_tokens=False avoids a double bos)
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
        # mask the shared prefix (the prompt), train on the rest (the haiku).
        # Common-prefix, not exact-prefix: the template can merge one token at the
        # prompt/haiku boundary, so prompt_ids is not always a clean prefix.
        k = 0
        while k < len(prompt_ids) and k < len(full_ids) and prompt_ids[k] == full_ids[k]:
            k += 1
        labels = [-100] * k + full_ids[k:]
        full_ids, labels = full_ids[:MAX_LEN], labels[:MAX_LEN]
        return {"input_ids": full_ids, "labels": labels,
                "attention_mask": [1] * len(full_ids)}

    ds = Dataset.from_list([tokenize_example(r) for r in rows])
    n_label = sum(1 for x in ds[0]["labels"] if x != -100)
    print(f"tokenized {len(ds)} examples; example {len(ds[0]['input_ids'])} tokens, "
          f"{n_label} unmasked (haiku) labels", flush=True)

    # all-linear: Gemma 4 wraps each projection in a custom Gemma4ClippableLinear
    # that peft can't target directly; all-linear finds the real nn.Linear inside
    # each wrapper. (Vision-tower linears get adapters too but stay untrained.)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.enable_input_require_grads()  # required for gradient checkpointing + LoRA

    args = TrainingArguments(
        output_dir="/cache/sft-out", num_train_epochs=epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=2e-4, logging_steps=1, bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=(["wandb"] if use_wandb else []),
        run_name=f"gemma4-e4b-lora-{len(rows)}pairs-{epochs}ep",
        save_strategy="no",
    )
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    trainer = Trainer(model=model, train_dataset=ds, args=args, data_collator=collator)
    trainer.train()

    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    cache.commit()
    print(f"saved adapter to {ADAPTER_DIR}", flush=True)
    return {"adapter": ADAPTER_DIR, "n": len(rows), "epochs": epochs}


@app.local_entrypoint()
def main(epochs: int = 3, limit: int = 0):
    rows = json.load(open(TRAIN))
    if limit:
        rows = rows[:limit]
    use_wandb = limit == 0  # smoke runs (limit set) skip wandb; full run logs it
    print(f"SFT on {len(rows)} pairs, {epochs} epochs (wandb={use_wandb}) ...")
    print(train.remote(rows, epochs=epochs, use_wandb=use_wandb))
