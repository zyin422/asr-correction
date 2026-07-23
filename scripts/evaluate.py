import gc
import torch

# Clean up VRAM from previous runs
for var in ['model', 'base_model', 'nli_model']:
    if var in globals():
        del globals()[var]
gc.collect()
torch.cuda.empty_cache()

import os
import re
import json
import editdistance
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, BitsAndBytesConfig
from peft import PeftModel

# Text normalization function
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[^\w\s']", '', text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", '', text)
    text = re.sub(r"[\d]", '', text)
    # Strip any decoding artifacts
    text = text.replace("取", "").replace("<|eot_id|>", "")
    return text.lower().strip()

# Word Error Rate (WER) computation
def calculate_wer(pred, ref):
    pred_words = pred.strip().split()
    ref_words = ref.strip().split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    return editdistance.eval(pred_words, ref_words) / len(ref_words)

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Fast WER post-correction evaluation.")
    # IMPORTANT: the adapter from Step 1 (train.py) is fine-tuned on the Instruct
    # model. Evaluating it on top of the BASE model re-introduces the autocomplete
    # collapse that Directive 1 was designed to fix. Default to Instruct; pass
    # --base-model meta-llama/Llama-3.1-8B only for legacy base-trained adapters.
    ap.add_argument("--base-model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--adapter-path",
                    default="qlora_output" if os.path.exists("qlora_output") else "models/qlora_output")
    ap.add_argument("--val-file",
                    default="val.jsonl" if os.path.exists("val.jsonl") else "data/val.jsonl",
                    help="validation JSONL; pass data/val_acoustic.jsonl for the Stage-4 acoustic benchmark")
    ap.add_argument("--predictions-out", default="data/val_predictions.json",
                    help="where to write predictions (must match calculate_semscore.py's input)")
    args = ap.parse_args()

    base_model_id = args.base_model
    adapter_path = args.adapter_path
    val_data_path = args.val_file
    predictions_out_path = args.predictions_out
    print(f"[config] base_model={base_model_id} adapter={adapter_path} "
          f"val={val_data_path} out={predictions_out_path}")

    print("Loading LLM Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Configuring 4-bit NF4 Quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    print("Loading Base Model in 4-bit on CUDA...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    print(f"Loading QLoRA adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    # Optimized stop and penalty configs to completely prevent runaway loops and speed up generation
    gen_cfg = GenerationConfig(
        num_beams=1,
        do_sample=False,
        max_new_tokens=40,
        eos_token_id=[tokenizer.eos_token_id, 128009],
        pad_token_id=tokenizer.pad_token_id,
    )

    if not os.path.exists(val_data_path):
        print(f"Error: Validation data path '{val_data_path}' does not exist.")
        return

    print(f"Reading {val_data_path}...")
    val_samples = []
    with open(val_data_path, "r", encoding="utf-8") as f:
        for line in f:
            val_samples.append(json.loads(line))
    print(f"Loaded {len(val_samples)} validation samples.")

    print("\nRunning Fast Post-Correction Evaluation (WER-only)...")
    print("="*80)

    results = []
    wer_scores_before = []
    wer_scores_after = []

    for idx, sample in enumerate(tqdm(val_samples)):
        prompt = sample["prompt"]
        target_raw = sample["completion"].replace("<|eot_id|>", "").strip()
        ref = clean_text(target_raw)

        # Parse baseline hypothesis (single or top multi-system candidate)
        hyp_match = re.search(r"### Best-hypothesis:\n(.*?)\n\n", prompt, re.DOTALL)
        if not hyp_match:
            hyp_match = re.search(r"1\. \[[^\]]+\]:\s*(.*?)\n\s*Phonemes:", prompt)
        hyp_raw = hyp_match.group(1).strip() if hyp_match else ""
        hypo = clean_text(hyp_raw)

        # Run Inference
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        input_len = inputs.input_ids.shape[1]
        with torch.no_grad():
            outputs = model.generate(**inputs, generation_config=gen_cfg)
        
        # Decode prediction (extract ONLY generated tokens)
        pred_tokens = outputs[0][input_len:]
        pred_correction = tokenizer.decode(pred_tokens, skip_special_tokens=True).strip()
        pred = clean_text(pred_correction)

        # Compute WER
        wer_before = calculate_wer(hypo, ref)
        wer_after = calculate_wer(pred, ref)

        wer_scores_before.append(wer_before)
        wer_scores_after.append(wer_after)

        results.append({
            "index": idx + 1,
            "hypothesis": hypo,
            "prediction": pred,
            "ground_truth": ref,
            "wer_before": wer_before,
            "wer_after": wer_after
        })

    # Save outputs
    out_dir = os.path.dirname(predictions_out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(predictions_out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved validation text predictions to: {predictions_out_path}")

    # Summary
    mean_wer_before = np.mean(wer_scores_before)
    mean_wer_after = np.mean(wer_scores_after)

    print("\n" + "="*80)
    print(f"Fast Evaluation Summary ({len(results)} Samples):")
    print(f"  Average WER Before Correction:  {mean_wer_before:.4f}")
    print(f"  Average WER After Correction:   {mean_wer_after:.4f}")
    if mean_wer_before > 0:
        reduction = (mean_wer_before - mean_wer_after) / mean_wer_before * 100
        print(f"  WER Relative Reduction:        {reduction:.2f}%")
    print("="*80)

    # Print worst cases for quick analysis
    results.sort(key=lambda x: x["wer_after"], reverse=True)
    print("\nWorst 10 Predictions (Sorted by WER After):")
    print("-"*80)
    for r in results[:10]:
        print(f"Index: {r['index']} | WER: Before: {r['wer_before']:.4f} -> After: {r['wer_after']:.4f}")
        print(f"  ASR Input:    {r['hypothesis']}")
        print(f"  Model Output: {r['prediction']}")
        print(f"  G. Truth:     {r['ground_truth']}")
        print("-"*80)

if __name__ == "__main__":
    main()
