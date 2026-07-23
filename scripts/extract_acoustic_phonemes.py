"""Extract phonemes directly from raw dysarthric ``.wav`` audio (Direction B).

Replaces the G2P information-bottleneck: instead of deriving phonemes from the
(error-laden) ASR text, we run a Wav2Vec2 CTC phoneme model on the audio so the
prompt carries genuine acoustic clues of the spoken words.

This script runs on a GPU host that holds the SAP audio files (the audio is not
in the repo). It:

1. Reproduces a deterministic, audio-linked train/val split from the annotation
   sheet (``acoustic_phonemes.deterministic_split`` — fixes the old
   non-reproducible split, and stores ``utterance_id``+``wav`` so each row's
   audio is unambiguous).
2. For every row in the requested split, locates the ``.wav``, loads it at
   16 kHz mono, and decodes phonemes with
   ``facebook/wav2vec2-xlsr-53-espeak-cv-ft`` (espeak phonemes).
3. Converts espeak -> ARPABET (best-effort) so the output is drop-in compatible
   with the ARPABET-trained adapter's prompt format.
4. Emits, per split:
     * ``<split>_acoustic.jsonl``   — {prompt, completion} with ACOUSTIC phonemes
                                      (schema-identical to val.jsonl -> the eval
                                      script and the loss-masker work unchanged).
     * ``<split>_acoustic_manifest.jsonl`` — full provenance (wav, g2p vs
                                      acoustic, raw espeak, audio_found flag).
   Missing audio falls back to G2P phonemes (flagged in the manifest) so the
   JSONL is always complete and evaluable.

Example (Colab/NCSA):
    python scripts/extract_acoustic_phonemes.py \\
        --audio-root /data/SAP/clips \\
        --splits val \\
        --fmt arpabet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running from repo root or from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from acoustic_phonemes import (  # noqa: E402
    build_example,
    deterministic_split,
    load_annotation_rows,
    normalize_phonemes,
)

DEFAULT_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
DEFAULT_CSV = "data/zixuan-annotation-sheet-phonemes.csv"
DEFAULT_OUT = "data"


def find_wav(audio_root: str, wav_name: str):
    """Locate an audio file by name under audio_root (recursive, then flat)."""
    if not audio_root:
        return None
    flat = Path(audio_root) / wav_name
    if flat.exists():
        return flat
    # recursive search (cached on first call via a module-level index)
    if not hasattr(find_wav, "_index"):
        find_wav._index = None
    if find_wav._index is None:
        idx = {}
        root = Path(audio_root)
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".mp3"}:
                idx.setdefault(p.name, p)
        find_wav._index = idx
    return find_wav._index.get(wav_name)


def load_audio_array(path, target_sr=16000):
    """Load mono float audio resampled to target_sr. Prefers librosa, then torchaudio."""
    try:
        import librosa  # type: ignore
        y, sr = librosa.load(str(path), sr=target_sr, mono=True)
        return y
    except Exception:
        pass
    import torch  # local import (GPU-host dep)
    try:
        import torchaudio  # type: ignore
        wav, sr = torchaudio.load(str(path))  # (C, T)
        wav = wav.mean(dim=0)
        if sr != target_sr:
            import math
            from torchaudio.functional import resample
            wav = resample(wav, sr, target_sr)
        return wav.numpy()
    except Exception as e:
        raise RuntimeError(f"could not load audio {path}: {e}")


def build_phoneme_extractor(model_id: str):
    """Load the Wav2Vec2 CTC phoneme model + processor. Returns (infer_fn, device)."""
    import torch  # GPU-host dep
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[model] loading {model_id} on {device} ...")
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def infer(audio_array):
        inputs = processor(audio_array, sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        logits = model(**inputs).logits
        pred_ids = torch.argmax(logits, dim=-1)[0]
        # processor.decode joins CTC tokens; this yields the espeak phoneme string.
        return processor.decode(pred_ids)

    return infer, device


def process_split(rows, infer_fn, args):
    """Extract acoustic phonemes for one split; return (examples, manifest, stats)."""
    examples, manifest = [], []
    found = missed = 0
    try:
        from tqdm import tqdm  # type: ignore
        it = tqdm(rows, desc=f"extract ({rows[0] and 'audio'})") if rows else rows
    except Exception:
        it = rows

    for i, row in enumerate(it):
        wav_name = row.get("wav", "").strip()
        path = find_wav(args.audio_root, wav_name) if wav_name else None
        rec = {
            "utterance_id": row.get("utterance_id", ""),
            "wav": wav_name,
            "hypothesis_norm": row.get("hypothesis_norm", "").strip(),
            "norm_trans": row.get("norm_trans", "").strip(),
            "g2p_phonemes": row.get("hypothesis_phonemes", "").strip(),
            "acoustic_raw": "",
            "acoustic_arpabet": "",
            "audio_found": False,
            "phoneme_source": "g2p_fallback",
        }
        phonemes = rec["g2p_phonemes"]  # safe default
        if path is not None:
            try:
                audio = load_audio_array(path, 16000)
                raw = infer_fn(audio)
                arpabet = normalize_phonemes(raw, fmt="arpabet")
                rec["acoustic_raw"] = normalize_phonemes(raw, fmt="raw")
                rec["acoustic_arpabet"] = arpabet
                rec["audio_found"] = True
                rec["phoneme_source"] = "acoustic"
                phonemes = arpabet if args.fmt == "arpabet" else rec["acoustic_raw"]
                found += 1
            except Exception as e:
                rec["phoneme_source"] = f"g2p_fallback(audio_error: {type(e).__name__})"
                missed += 1
                if args.verbose:
                    print(f"  [warn] {wav_name}: {e}")
        else:
            missed += 1
            if args.verbose and i < 5:
                print(f"  [miss] audio not found: {wav_name}")

        examples.append(build_example(row, phonemes))
        manifest.append(rec)

    return examples, manifest, {"found": found, "missed": missed, "total": len(rows)}


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--audio-root", required=True,
                    help="directory holding the SAP .wav clips (searched recursively)")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["train", "val", "train", "both"])
    ap.add_argument("--fmt", default="arpabet", choices=["arpabet", "raw"],
                    help="phoneme format placed into the prompt")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rows", type=int, default=0, help="cap rows per split (0 = all)")
    ap.add_argument("--list-vocab", action="store_true",
                    help="print the model's phoneme vocab and exit (audit espeak->ARPABET table)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.list_vocab:
        from transformers import Wav2Vec2Processor  # type: ignore
        proc = Wav2Vec2Processor.from_pretrained(args.model_id)
        vocab = proc.tokenizer.get_vocab()
        print(f"[vocab] {len(vocab)} tokens for {args.model_id}:")
        for tok, idx in sorted(vocab.items(), key=lambda kv: kv[1]):
            print(f"  {idx:3d}  {tok!r}")
        return

    print(f"[data] reading {args.csv} ...")
    rows = load_annotation_rows(args.csv)
    train_rows, val_rows = deterministic_split(rows, val_ratio=args.val_ratio, seed=args.seed)
    print(f"[split] train={len(train_rows)} val={len(val_rows)} "
          f"(deterministic grouped split, seed={args.seed})")

    infer_fn, device = build_phoneme_extractor(args.model_id)

    splits = {"train": train_rows, "val": val_rows} if "both" in args.splits or set(args.splits) == {"train", "val"} \
        else {s: (train_rows if s == "train" else val_rows) for s in args.splits}

    os.makedirs(args.out_dir, exist_ok=True)
    for name, srows in splits.items():
        if args.max_rows:
            srows = srows[: args.max_rows]
        print(f"\n[extract] split={name} rows={len(srows)} fmt={args.fmt}")
        examples, manifest, stats = process_split(srows, infer_fn, args)
        out_jsonl = Path(args.out_dir) / f"{name}_acoustic.jsonl"
        out_manifest = Path(args.out_dir) / f"{name}_acoustic_manifest.jsonl"
        write_jsonl(out_jsonl, examples)
        write_jsonl(out_manifest, manifest)
        pct = 100.0 * stats["found"] / max(1, stats["total"])
        print(f"[done] {name}: wrote {len(examples)} rows")
        print(f"       acoustic coverage: {stats['found']}/{stats['total']} audio found ({pct:.1f}%), "
              f"{stats['missed']} fell back to G2P")
        print(f"       -> {out_jsonl}")
        print(f"       -> {out_manifest}")

    print("\nNext: evaluate {split}_acoustic.jsonl with evaluate_phoneme_model_fast.py "
          "(point it at the new file) and compare WER/SemScore vs the G2P baseline.")


if __name__ == "__main__":
    main()
