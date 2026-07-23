#!/usr/bin/env python3
import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def merge_model(base_model_name, lora_path, output_dir, token=None):
    print(f"Loading tokenizer for {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=token)
    
    print(f"Loading base model {base_model_name} (this may take a few minutes)...")
    # Load base model in float16 for precision during merge
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="cpu",  # Load on CPU if VRAM is tight, or "auto" for GPU
        token=token
    )
    
    print(f"Loading LoRA adapter from {lora_path}...")
    model = PeftModel.from_pretrained(base_model, lora_path, token=token)
    
    print("Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()
    
    print(f"Saving merged model to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    merged_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Merge complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge LoRA weights onto a base Hugging Face model.")
    parser.add_argument("--base", type=str, default="meta-llama/Llama-3.1-8B", help="Base model name")
    parser.add_argument("--lora", type=str, default="xiuwenz2/Llama-3.1-8B-ft-SAP-Hypo5", help="LoRA adapter name/path")
    parser.add_argument("--out", type=str, default="./merged_llama_sap", help="Output directory")
    parser.add_argument("--token", type=str, default=None, help="HuggingFace API token")
    
    args = parser.parse_args()
    merge_model(args.base, args.lora, args.out, token=args.token)
