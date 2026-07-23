"""Acoustic-phoneme pipeline for ASR post-correction (Direction B / "step 2").

The current pipeline derives phonemes from the **ASR text** via G2P
(``hypothesis_phonemes`` in the annotation sheet). That propagates ASR errors:
if the recognizer slurs *"refills on my aricept"* as *"read on but do not look
at this"*, the G2P phonemes are ``/R EH1 D AA1 N .../`` — zero acoustic hint of
the true words, so correction is impossible.

This module provides the pieces to instead extract phonemes **directly from the
raw ``.wav`` audio** with a Wav2Vec2 CTC phoneme model, then rebuild the SFT
prompt with those acoustic phonemes — keeping the prompt template byte-identical
to ``prepare_dataset.py`` so the masking (Directive 2) and the trained adapter's
expected format are preserved.

Public surface
--------------
* ``build_prompt(hyp_norm, phonemes)`` / ``build_completion(norm_trans)`` —
  byte-identical to the existing SFT schema.
* ``deterministic_split(rows, val_ratio, seed)`` — a reproducible grouped split
  on ``utterance_id`` (fixes a latent bug: ``prepare_dataset.py`` iterated a
  ``set`` of strings whose order depends on ``PYTHONHASHSEED``, making the old
  split non-reproducible). Determinism comes from sorting the unique ids first.
* ``ESPEAK_TO_ARPABET`` + ``to_arpabet(espeak_str)`` — best-effort conversion so
  espeak phonemes are drop-in compatible with the ARPABET-trained adapter.
* ``normalize_phonemes(raw, fmt)`` — clean up + format a model phoneme string.

The heavy model inference lives in ``extract_acoustic_phonemes.py`` (GPU host);
this module is intentionally importable / unit-testable on a laptop.
"""
from __future__ import annotations

import csv
import random
import re
from typing import Dict, List, Sequence, Tuple

# ---------------------------------------------------------------------------
# Prompt schema — MUST stay byte-identical to scripts/prepare_dataset.py.
# The response delimiter (`### Response:\n`) is what Directive 2 masks to -100.
# ---------------------------------------------------------------------------
INSTRUCTION = (
    "Below is the best-hypotheses transcribed from speech recognition system. "
    "Please try to revise it using the phonetic pronunciation, and write the "
    "response for the true transcription."
)
RESPONSE_DELIMITER = "### Response:\n"
EOT_TOKEN = "<|eot_id|>"


def build_prompt(hyp_norm: str, phonemes: str) -> str:
    """Build the SFT prompt. Byte-identical to prepare_dataset.py (verified)."""
    return (
        f"{INSTRUCTION}\n\n"
        f"### Best-hypothesis:\n{hyp_norm}\n\n"
        f"### Phonetic Pronunciation:\n/{phonemes}/\n\n"
        f"{RESPONSE_DELIMITER}"
    )


def build_completion(norm_trans: str) -> str:
    return f"{norm_trans}{EOT_TOKEN}"


def parse_prompt(prompt: str) -> Tuple[str, str]:
    """Inverse of build_prompt -> (hypothesis_norm, phonemes). For diagnostics."""
    body = prompt.split("### Best-hypothesis:\n", 1)[1]
    hyp, rest = body.split("\n\n### Phonetic Pronunciation:\n/", 1)
    phon = rest.rsplit("/\n\n### Response:\n", 1)[0]
    return hyp, phon


# ---------------------------------------------------------------------------
# Deterministic, reproducible grouped split (fixes prepare_dataset.py's bug).
# ---------------------------------------------------------------------------
def deterministic_split(
    rows: Sequence[Dict[str, str]],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Grouped train/val split on ``utterance_id`` that is reproducible across
    processes (unlike prepare_dataset.py, which iterated an unordered ``set``).

    Determinism: unique utterance ids are *sorted* before seeding ``random``,
    so the partition no longer depends on PYTHONHASHSEED. Grouping on
    ``utterance_id`` keeps every row of an audio clip (across ASR systems) in
    one side — no speaker/utterance leakage between train and val.
    """
    if not rows:
        return [], []
    unique_ids = sorted({r["utterance_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(unique_ids)
    cut = int(len(unique_ids) * (1.0 - val_ratio))
    train_ids = set(unique_ids[:cut])
    val_ids = set(unique_ids[cut:])
    train = [r for r in rows if r["utterance_id"] in train_ids]
    val = [r for r in rows if r["utterance_id"] in val_ids]
    return train, val


def load_annotation_rows(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# espeak -> ARPABET conversion (best-effort).
#
# facebook/wav2vec2-xlsr-53-espeak-cv-ft outputs espeak phonemes (an IPA-like
# notation), NOT ARPABET. The trained adapter expects ARPABET (e.g. "W EY1 K"),
# so to evaluate the current adapter on acoustic phonemes we convert. This is a
# lossy approximation: espeak makes fewer vowel distinctions than ARPABET and
# carries no lexical stress. Treat results as a pilot signal, not ground truth.
# For a clean experiment, fine-tune a fresh adapter on the raw espeak phonemes.
# ---------------------------------------------------------------------------
ESPEAK_TO_ARPABET: Dict[str, str] = {
    # monophthongs
    "i": "IY", "i:": "IY", "ɪ": "IH", "y": "IY", "y:": "IY",
    "e": "EH", "e:": "EY", "ɛ": "EH", "ɛː": "EH", "æ": "AE", "a": "AA",
    "ɑ": "AA", "ɑː": "AA", "ɒ": "AA", "o": "OW", "o:": "OW", "ɔ": "AO",
    "ɔː": "AO", "ʊ": "UH", "u": "UW", "u:": "UW", "ɯ": "UW", "ʉ": "UW",
    "ʌ": "AH", "ɜ": "ER", "ɜː": "ER", "ə": "AH", "ɐ": "AH", "ɚ": "ER",
    "ɝ": "ER", "ɘ": "IH", "ɵ": "UH", "ɵː": "UH",
    # diphthongs
    "eɪ": "EY", "eI": "EY", "oʊ": "OW", "oU": "OW", "əʊ": "OW",
    "aɪ": "AY", "aI": "AY", "aʊ": "AW", "aU": "AW", "ɔɪ": "OY", "OI": "OY",
    "ɪə": "IY", "ɪː": "IH", "eə": "EH", "ʊə": "UH",
    # consonants
    "p": "P", "b": "B", "t": "T", "d": "D", "k": "K", "g": "G", "ɡ": "G",
    "f": "F", "v": "V", "θ": "TH", "ð": "DH", "s": "S", "z": "Z", "ʃ": "SH",
    "ʒ": "ZH", "h": "HH", "m": "M", "n": "N", "ŋ": "NG", "ɲ": "NG", "ɳ": "N",
    "l": "L", "ɫ": "L", "r": "R", "ɾ": "R", "ɹ": "R", "w": "W", "j": "Y",
    "ʝ": "Y", "tʃ": "CH", "tS": "CH", "ʧ": "CH", "dʒ": "JH", "dZ": "JH",
    "ʤ": "JH", "ʔ": "T", "ʍ": "W", "ç": "HH", "x": "K", "ɣ": "G", "ʃː": "SH",
    # affricates / clusters sometimes emitted as combined tokens
    "ts": "T S", "dz": "D Z",
}

# Tokens the espeak CTC decoder emits that are not phonemes — strip them.
_NONPHONEME_TOKENS = {"", "|", "_", "<pad>", "<unk>", "[PAD]", "[UNK]"}


def _tokenize_espeak(raw: str) -> List[str]:
    """Split a decoded espeak string into phoneme tokens.

    espeak output is whitespace-separated; some tokenizers also use ``|`` as a
    word-boundary marker. We drop boundaries and split on whitespace.
    """
    cleaned = raw.replace("|", " ")
    return [t for t in re.split(r"\s+", cleaned.strip()) if t and t not in _NONPHONEME_TOKENS]


def to_arpabet(espeak_str: str, unknown_pass_through: bool = True) -> str:
    """Convert a decoded espeak phoneme string to space-separated ARPABET.

    Multi-character espeak tokens (e.g. ``tʃ``, ``eɪ``) are matched greedily by
    longest prefix. Unknown tokens are passed through unchanged when
    ``unknown_pass_through`` (useful for spotting vocab gaps), else dropped.
    """
    # Normalize a few common ASCII aliases the model may emit.
    norm = espeak_str.replace("ʤ", "dʒ").replace("ʧ", "tʃ").replace("ɡ", "g")
    tokens = re.split(r"\s+", norm.strip())
    out: List[str] = []
    for tok in tokens:
        if tok in _NONPHONEME_TOKENS:
            continue
        if tok in ESPEAK_TO_ARPABET:
            out.append(ESPEAK_TO_ARPABET[tok])
            continue
        # greedy longest-prefix match for joined tokens (no internal space)
        matched: List[str] = []
        i = 0
        while i < len(tok):
            for span in (3, 2, 1):
                piece = tok[i:i + span]
                if piece in ESPEAK_TO_ARPABET:
                    matched.append(ESPEAK_TO_ARPABET[piece])
                    i += span
                    break
            else:
                if unknown_pass_through:
                    matched.append(tok[i:])
                i += 1
        if matched:
            out.append(" ".join(matched))
    return " ".join(t for t in out if t)


def normalize_phonemes(raw_espeak: str, fmt: str = "arpabet") -> str:
    """Format a raw model output into the prompt's `/.../` payload.

    fmt == "arpabet" -> best-effort ARPABET (compatible with current adapter).
    fmt == "raw"     -> cleaned espeak tokens (for retraining experiments).
    """
    if fmt == "raw":
        return " ".join(_tokenize_espeak(raw_espeak))
    if fmt == "arpabet":
        return to_arpabet(raw_espeak)
    raise ValueError(f"unknown fmt {fmt!r}; use 'arpabet' or 'raw'")


def build_example(row: Dict[str, str], phonemes: str) -> Dict[str, str]:
    """Assemble a {prompt, completion} record for one annotation row + phonemes."""
    return {
        "prompt": build_prompt(row["hypothesis_norm"].strip(), phonemes),
        "completion": build_completion(row["norm_trans"].strip()),
    }
