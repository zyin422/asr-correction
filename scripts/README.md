# Scripts Directory Overview

This directory contains the essential Python scripts used for dataset formatting, QLoRA fine-tuning, model evaluation, and phonetic feature extraction in the ASR post-correction project.

---

## 1. Core Model Pipeline

- **`train.py`**: QLoRA SFT training script for `Llama-3.1-8B-Instruct` (with completion-only label masking).
- **`asr_sft_tokenize.py`**: Data tokenization module implementing prompt label masking (`-100` ignore index).
- **`evaluate.py`**: Unified batched GPU evaluation script (generates predictions and computes WER).
- **`calculate_semscore.py`**: Computes SemScore (combining NLI Entailment, BERTScore F1, and Phonetic similarity).
- **`report_benchmark.py`**: Aggregates prediction JSON files and prints comparative benchmark tables.

---

## 2. Phoneme Feature Extraction & Utilities

- **`extract_acoustic_phonemes.py`**: Extracts acoustic phoneme sequences directly from raw `.wav` audio using `facebook/wav2vec2-xlsr-53-espeak-cv-ft`.
- **`acoustic_phonemes.py`**: Converts espeak IPA acoustic phonemes into standard ARPABET representations.
- **`merge_lora.py`**: Merges trained LoRA adapter weights into base Llama model checkpoints.

---

## 3. Data Preparation & Utilities

- **`prepare_dataset.py`**: Formats raw ASR hypotheses into `train.jsonl` and `val.jsonl` splits for Model A (text-only) and Model B (phoneme-assisted).
- **`sync_telegram.py`**: Utility script to download and update project conversation logs from Telegram.

---

## Unit Tests

Unit tests are located in the `tests/` directory:
- `tests/test_acoustic_phonemes.py`: Verifies espeak-to-ARPABET phoneme conversion mapping and split determinism.
- `tests/test_loss_masking.py`: Verifies prompt-side label masking and EOT stop token preservation.
