"""QLoRA Supervised Fine-Tuning for ASR Post-Correction.

Fine-tunes Llama-3.1-8B-Instruct using 4-bit NF4 QLoRA on ASR hypothesis
and phoneme-assisted prompts. Enforces strict completion-only loss masking
so that loss is computed exclusively on ground-truth target tokens.
"""
import argparse
import os

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from asr_sft_tokenize import (
    RightPadCollator,
    build_token_ids,
    verify_loss_masking,
)

# ---------------------------------------------------------------------------
# Default Configuration (Optimized for Overfitting Elimination)
# ---------------------------------------------------------------------------
DEFAULT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_TRAIN_FILE = "data/train.jsonl"
DEFAULT_VAL_FILE = "data/val.jsonl"
DEFAULT_OUTPUT_DIR = os.environ.get("ASR_OUTPUT_DIR", "./qlora_output")

MAX_LENGTH = 1024          # covers data tail
PER_DEVICE_BATCH = 2
GRAD_ACCUM = 8             # effective batch = 16
MAX_GRAD_NORM = 0.3        # clip threshold


def pick_compute_dtype() -> torch.dtype:
    """Directive 3: bfloat16 on modern HW (A100/L4/NCSA/L40S), float16 fallback (T4)."""
    has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if has_bf16 else torch.float16
    print(f"[precision] CUDA={torch.cuda.is_available()} BF16-supported={has_bf16} "
          f"-> compute_dtype={dtype}")
    return dtype


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA SFT for ASR post-correction")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model ID")
    parser.add_argument("--train-file", default=DEFAULT_TRAIN_FILE, help="Path to train JSONL")
    parser.add_argument("--val-file", default=DEFAULT_VAL_FILE, help="Path to val JSONL")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save adapter")
    parser.add_argument("--learning-rate", type=float, default=3e-5, help="Learning rate (default: 3e-5)")
    parser.add_argument("--num-epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank r (default: 8)")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (default: 16)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    compute_dtype = pick_compute_dtype()

    print(f"[config] model_id={args.model_id}")
    print(f"[config] train_file={args.train_file} val_file={args.val_file}")
    print(f"[config] output_dir={args.output_dir}")
    print(f"[config] lr={args.learning_rate} epochs={args.num_epochs} r={args.lora_r} alpha={args.lora_alpha}")

    # 1. Datasets
    print("[data] loading JSONL datasets...")
    raw = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})

    # 2. Tokenizer
    print(f"[tokenizer] loading {args.model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 3. Tokenize with strict completion-only loss masking
    print("[data] tokenizing with strict completion-only labels (-100 on prompt)...")
    train_ds = raw["train"].map(
        lambda ex: build_token_ids(ex["prompt"], ex["completion"], tokenizer, MAX_LENGTH),
        remove_columns=raw["train"].column_names,
        desc="tokenize-train",
    )
    val_ds = raw["validation"].map(
        lambda ex: build_token_ids(ex["prompt"], ex["completion"], tokenizer, MAX_LENGTH),
        remove_columns=raw["validation"].column_names,
        desc="tokenize-val",
    )

    verify_loss_masking(
        tokenizer,
        MAX_LENGTH,
        samples=raw["train"].select(range(3)),
        show=3,
    )

    # 4. 4-bit NF4 Quantization
    print("[quant] configuring 4-bit NF4 + double quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    # 5. Load model
    print(f"[model] loading {args.model_id} in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    # 6. LoRA Configuration
    print(f"[peft] configuring LoRA r={args.lora_r} alpha={args.lora_alpha} on all 7 linear modules...")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 7. TrainingArguments
    has_bf16 = compute_dtype is torch.bfloat16
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=MAX_GRAD_NORM,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=not has_bf16,
        bf16=has_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=42,
    )

    # 8. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=RightPadCollator(pad_token_id=tokenizer.pad_token_id),
        processing_class=tokenizer,
    )

    # 9. Train
    print(f"[train] starting {args.num_epochs}-epoch QLoRA SFT...")
    ckpt = args.output_dir if (os.path.exists(args.output_dir) and any(f.startswith("checkpoint-") for f in os.listdir(args.output_dir))) else None
    trainer.train(resume_from_checkpoint=ckpt)
    print("[train] complete.")

    # 10. Save
    print(f"[save] writing adapter + tokenizer to {args.output_dir} ...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[save] done. Artifacts ready in {args.output_dir}")


if __name__ == "__main__":
    main()
