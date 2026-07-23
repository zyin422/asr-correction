import csv
import random
import json
import os

# Define the template requested for fine-tuning
PROMPT_TEMPLATE = """Below is the best-hypotheses transcribed from speech recognition system. Please try to revise it using the phonetic pronunciation, and write the response for the true transcription.

### Best-hypothesis:
{hypothesis_norm}

### Phonetic Pronunciation:
/{hypothesis_phonemes}/


### Response:
{norm_trans}<|eot_id|>"""

def main():
    csv_path = "data/zixuan-annotation-sheet-phonemes.csv"
    train_out_path = "data/train.jsonl"
    val_out_path = "data/val.jsonl"
    train_text_only_path = "data/train_text_only.jsonl"
    val_text_only_path = "data/val_text_only.jsonl"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find dataset at {csv_path}")

    # 1. Read all rows using DictReader so we can access columns by name
    print(f"Reading {csv_path}...")
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Loaded {len(rows)} total rows.")

    # 2. Extract unique utterance IDs to perform grouped split
    # Sort first to guarantee reproducibility across PYTHONHASHSEED runs
    unique_ids = sorted(list(set(row["utterance_id"] for row in rows)))
    print(f"Found {len(unique_ids)} unique utterance IDs.")

    # Shuffle the unique IDs with a fixed seed for reproducibility
    random.seed(42)
    random.shuffle(unique_ids)

    # 3. Split unique IDs into 90% train, 10% validation
    split_idx = int(len(unique_ids) * 0.9)
    train_ids = set(unique_ids[:split_idx])
    val_ids = set(unique_ids[split_idx:])

    print(f"Split distribution: {len(train_ids)} train utterances, {len(val_ids)} validation utterances.")

    # 4. Filter rows and format them using the prompt template
    train_dataset = []
    val_dataset = []
    train_text_only_dataset = []
    val_text_only_dataset = []

    for row in rows:
        utt_id = row.get("utterance_id")
        hyp_norm = row.get("hypothesis_norm", "").strip()
        hyp_phon = row.get("hypothesis_phonemes", "").strip()
        norm_trans = row.get("norm_trans", "").strip()

        # Format phoneme-assisted prompt and completion
        prompt_phoneme = (
            "Below is the best-hypotheses transcribed from speech recognition system. "
            "Please try to revise it using the phonetic pronunciation, and write the response for the true transcription.\n\n"
            f"### Best-hypothesis:\n{hyp_norm}\n\n"
            f"### Phonetic Pronunciation:\n/{hyp_phon}/\n\n"
            "### Response:\n"
        )

        # Format text-only baseline prompt (no phonetic pronunciation block)
        prompt_text_only = (
            "Below is the best-hypotheses transcribed from speech recognition system. "
            "Please try to revise it, and write the response for the true transcription.\n\n"
            f"### Best-hypothesis:\n{hyp_norm}\n\n"
            "### Response:\n"
        )
        
        completion = f"{norm_trans}<|eot_id|>"

        example_phoneme = {"prompt": prompt_phoneme, "completion": completion}
        example_text_only = {"prompt": prompt_text_only, "completion": completion}

        if utt_id in train_ids:
            train_dataset.append(example_phoneme)
            train_text_only_dataset.append(example_text_only)
        elif utt_id in val_ids:
            val_dataset.append(example_phoneme)
            val_text_only_dataset.append(example_text_only)

    print(f"Formatted {len(train_dataset)} training examples (phoneme & text-only).")
    print(f"Formatted {len(val_dataset)} validation examples (phoneme & text-only).")

    # 5. Save splits as JSONL files
    print(f"Saving phoneme datasets to {train_out_path} and {val_out_path}...")
    with open(train_out_path, "w", encoding="utf-8") as f:
        for item in train_dataset:
            f.write(json.dumps(item) + "\n")
    with open(val_out_path, "w", encoding="utf-8") as f:
        for item in val_dataset:
            f.write(json.dumps(item) + "\n")

    print(f"Saving text-only baseline datasets to {train_text_only_path} and {val_text_only_path}...")
    with open(train_text_only_path, "w", encoding="utf-8") as f:
        for item in train_text_only_dataset:
            f.write(json.dumps(item) + "\n")
    with open(val_text_only_path, "w", encoding="utf-8") as f:
        for item in val_text_only_dataset:
            f.write(json.dumps(item) + "\n")

    print("Dataset preparation complete for both Phoneme and Text-Only Baseline!")

if __name__ == "__main__":
    main()