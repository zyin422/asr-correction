# Task Specification for GLM5.2 Coding Agent: ASR Post-Correction 2-Model Fine-Tuning & Benchmarking

> **Target Model:** `meta-llama/Llama-3.1-8B-Instruct`  
> **Benchmark Dataset:** `xiuwenz2/SAP-Hypo5` (HuggingFace)  
> **Target Paper:** EACL 2027 Submission (August 3, 2026)

---

## 🎯 Task Objective & Execution Directive
You are the **GLM5.2 Coding Agent**. Execute this pipeline directly without overthinking, unnecessary code modifications, or extra diagnostic loops. 

You will train and evaluate **two distinct models** under identical hyperparameter settings to benchmark the incremental quality gain contributed specifically by phonetic guidance over text-only fine-tuning.

---

## ⚙️ Optimized Hyperparameters (Overfitting Prevention)
* **Base Model:** `meta-llama/Llama-3.1-8B-Instruct`
* **Learning Rate (`learning_rate`):** `3e-5` (reduced from `2e-4` to prevent aggressive rewriting)
* **Epochs (`num_epochs`):** `3` (reduced from `5` to prevent template overfitting)
* **LoRA Rank (`lora_r`):** `8` (reduced from `16` for conservative editing)
* **LoRA Alpha (`lora_alpha`):** `16` (reduced from `32`)
* **LoRA Dropout:** `0.05`
* **Batch Size:** `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 8` (effective batch size = 16)
* **Max Length (`max_length`):** `1024`

---

## 📊 Dataset: `xiuwenz2/SAP-Hypo5` & Local Formatting
The dataset is available on HuggingFace as `xiuwenz2/SAP-Hypo5`.

### Local Dataset Prep
Execute dataset generation to create deterministic train/val splits for both models:
```bash
python scripts/prepare_dataset.py
```
* **Text-Only Baseline Splits:** `data/train_text_only.jsonl` & `data/val_text_only.jsonl`
* **Phoneme-Assisted Splits:** `data/train.jsonl` & `data/val.jsonl`

---

## 🚀 Execution Workflow (Step-by-Step)

### Step 1: Environment Setup
```bash
pip install -q transformers peft bitsandbytes datasets editdistance g2p_en bert_score
export HF_TOKEN="your_hf_access_token"
```

### Step 2: Fine-Tune Model A (Text-Only Baseline)
```bash
python scripts/train.py \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --train-file data/train_text_only.jsonl \
  --val-file data/val_text_only.jsonl \
  --output-dir /workspace/qlora_output_baseline \
  --learning-rate 3e-5 \
  --num-epochs 3 \
  --lora-r 8 \
  --lora-alpha 16
```

### Step 3: Fine-Tune Model B (Phoneme-Assisted Model)
```bash
python scripts/train.py \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --train-file data/train.jsonl \
  --val-file data/val.jsonl \
  --output-dir /workspace/qlora_output_phoneme \
  --learning-rate 3e-5 \
  --num-epochs 3 \
  --lora-r 8 \
  --lora-alpha 16
```

### Step 4: Run Fast WER Evaluation
```bash
# Evaluate Text-Only Baseline
python scripts/evaluate_phoneme_model_fast.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --adapter-path /workspace/qlora_output_baseline \
  --val-file data/val_text_only.jsonl \
  --predictions-out data/val_predictions_baseline.json

# Evaluate Phoneme-Assisted Model
python scripts/evaluate_phoneme_model_fast.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --adapter-path /workspace/qlora_output_phoneme \
  --val-file data/val.jsonl \
  --predictions-out data/val_predictions_phoneme.json
```

### Step 5: Compute Offline SemScore
```bash
# SemScore for Model A (Text-Only Baseline)
python scripts/calculate_semscore_offline.py --predictions data/val_predictions_baseline.json

# SemScore for Model B (Phoneme-Assisted Model)
python scripts/calculate_semscore_offline.py --predictions data/val_predictions_phoneme.json
```

---

## 📈 Final Benchmarking Output
Print a 3-way performance comparison table:

| Condition / Model | Average WER | Average SemScore | Improved Cases | Preserved Cases | Regressed Cases |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Uncorrected ASR Input** | 36.56% | 0.6589 | — | — | — |
| **Model A: Text-Only Fine-Tuned** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Model B: Phoneme-Assisted Model** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 🛑 Post-Task Cleanup Directive
Upon completing the benchmark reporting, immediately terminate all GPU pods to prevent extra billing.
