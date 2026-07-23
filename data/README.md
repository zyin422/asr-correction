# Data Directory Overview

This directory contains the annotated datasets, processed JSONL training/validation splits, and evaluation predictions for the ASR post-correction project.

---

## 1. Human Annotation Datasets

- `zixuan-annotation-sheet-phonemes.csv`: Master dataset containing 1,000 annotation entries (250 unique audio utterances evaluated across 4 ASR systems: `sys1_whisper-large-v2`, `sys2_whisper-large-v2-ft`, `sys3_parakeet-tdt-0.6b-v2`, and `sys4_canary-qwen-2.5b`). Includes ground truth transcripts, ASR hypotheses, G2P ARPABET phonemes, individual annotator scores, standard deviation (`SD`), and calculated `SemScore`.
- `zixuan-annotation-sheet.csv`: Initial 1,000-row human annotation dataset prior to phonetic augmentation.
- `zixuan-annotation-sheet-phonemes-test.csv`: Small test split derived from the annotation sheet.

---

## 2. Processed Training & Validation Splits (JSONL)

### Phoneme-Assisted Splits (Model B)
- `val.jsonl`: Validation set (100 samples) formatted with ASR hypotheses and G2P ARPABET phonemes.

### Text-Only Baseline Splits (Model A)
- `train_text_only.jsonl`: Training split (3,000 samples) formatted with raw text hypotheses without phoneme blocks.
- `val_text_only.jsonl`: Validation split (100 samples) formatted for text-only baseline evaluation.

---

## 3. Model Prediction Files (JSON)

- `val_predictions.json`: Evaluation outputs from the G2P phoneme-assisted model.

---

## 4. Communication Logs

- `telegram_messages.json`: Local cache of project discussion messages synced from the team Telegram chat.
