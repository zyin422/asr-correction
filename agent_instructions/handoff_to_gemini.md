# Handoff → GPU Agent (Gemini 3.6 Flash) — 2026-07-21

**From:** GLM5.2 local coding agent (macOS, no GPU).
**Task:** `agent_instructions/coding_agent_instructions.md` — 2-model QLoRA fine-tune + benchmark for the EACL 2027 paper (deadline Aug 3, 2026).
**Status:** Local verification complete; **all GPU steps (train ×2, WER eval ×2) NOT started** — they require CUDA + `bitsandbytes` + `datasets`, which the local Mac lacks.

---

## ✅ Already done locally (verified, no GPU needed)
- **Data splits present & valid** — `data/train.jsonl` (900), `data/val.jsonl` (100), `data/train_text_only.jsonl` (900), `data/val_text_only.jsonl` (100). Schema `{"prompt","completion"}`, completions end with `<|eot_id|>`. `scripts/prepare_dataset.py` need not be re-run (reproducible split sorts utterance_ids + `seed=42` if you do).
- **Scripts reviewed & CLI args match the instruction's optimized hyperparameters:**
  - `scripts/train.py` — defaults already `lr=3e-5, epochs=3, lora_r=8, lora_alpha=16`; strict completion-only `-100` masking (verified by `scripts/test_loss_masking.py`, 19/19), 4-bit NF4, LoRA on all 7 linear modules. Defaults to **Instruct** base (Directive 1).
  - `scripts/evaluate_phoneme_model_fast.py` — WER-only, defaults to **Instruct** base (correct — do NOT eval on the base model or autocomplete collapse returns), fp16 4-bit, `max_new_tokens=40`, greedy.
  - `scripts/calculate_semscore_offline.py` — NLI + BERTScore + phonetic-edit, runs on **CPU** (safe anywhere). Writes per-sample `semscore_before/after` back into the predictions JSON.
- **Local env confirmed missing:** `bitsandbytes`, `datasets`, `g2p_en`, `bert_score`, `nltk` (all import-fail on the Mac). Install them on the GPU host — Step 1 below.

## ⚠️ Gap the GPU agent must close
**No script prints the final 3-way table.** `calculate_semscore_offline.py` leaves per-sample `semscore_before`/`semscore_after` in each predictions file but never categorizes Improved/Preserved/Regressed or emits the benchmark table. You must add a small report step (spec at the bottom). Also **decide the "Preserved" tolerance** (prior report used 14/63/23 — likely WER/text-equality based; document your definition).

---

## ▶️ Exact command sequence (run on the GPU host)

### Step 1 — Env
```bash
pip install -q transformers peft bitsandbytes datasets editdistance g2p_en bert_score accelerate nltk
export HF_TOKEN="your_hf_access_token"
```

### Step 2 — Fine-Tune Model A (Text-Only Baseline)
```bash
python scripts/train.py \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --train-file data/train_text_only.jsonl --val-file data/val_text_only.jsonl \
  --output-dir /workspace/qlora_output_baseline \
  --learning-rate 3e-5 --num-epochs 3 --lora-r 8 --lora-alpha 16
```

### Step 3 — Fine-Tune Model B (Phoneme-Assisted)
```bash
python scripts/train.py \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --output-dir /workspace/qlora_output_phoneme \
  --learning-rate 3e-5 --num-epochs 3 --lora-r 8 --lora-alpha 16
```

### Step 4 — Fast WER Evaluation (each model on its own val split)
```bash
python scripts/evaluate_phoneme_model_fast.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --adapter-path /workspace/qlora_output_baseline \
  --val-file data/val_text_only.jsonl \
  --predictions-out data/val_predictions_baseline.json

python scripts/evaluate_phoneme_model_fast.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --adapter-path /workspace/qlora_output_phoneme \
  --val-file data/val.jsonl \
  --predictions-out data/val_predictions_phoneme.json
```
> Capture each run's printed **Average WER Before** (= uncorrected ASR, ≈36.56%) and **Average WER After** (= that model's WER) for the table.

### Step 5 — Offline SemScore (CPU-ok)
```bash
python scripts/calculate_semscore_offline.py --predictions data/val_predictions_baseline.json
python scripts/calculate_semscore_offline.py --predictions data/val_predictions_phoneme.json
```

### Step 6 — Final 3-way table (NEW — write a small script, e.g. `scripts/report_benchmark.py`)
Read the two SemScore-enriched prediction files and emit:

| Condition / Model | Average WER | Average SemScore | Improved | Preserved | Regressed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Uncorrected ASR Input | 0.3656 | 0.6589 | — | — | — |
| Model A: Text-Only | *from Step 4/5* | *mean semscore_after* | *count* | *count* | *count* |
| Model B: Phoneme-Assisted | *from Step 4/5* | *mean semscore_after* | *count* | *count* | *count* |

**Categorization spec** (per sample, using `semscore_before` vs `semscore_after`):
- pick an epsilon, e.g. `1e-3`
- `improved` = `after - before > eps`; `regressed` = `after - before < -eps`; `preserved` = `|after - before| <= eps`
- Average SemScore = mean of `semscore_after`; Uncorrected row uses mean of `semscore_before` (should reproduce ≈0.6589 — a good sanity check).

### Step 7 — Cleanup
Terminate all GPU pods immediately after reporting (billing directive).

---

## Comparison anchor (yesterday's overfit run, to beat)
Old 5-epoch / lr 2e-4 / r16: WER 36.56% → **44.80%** (worse), SemScore 0.6589 → **0.6202**, case split 14 / 63 / 23. The new conservative config (lr 3e-5, 3 epochs, r8) should shrink regressions and ideally bring WER below 36.56%.
