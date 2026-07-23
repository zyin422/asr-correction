"""Tokenization and completion-only loss masking for ASR post-correction.

Sets prompt-side tokens to -100 (ignored by CrossEntropyLoss) so that loss is
computed exclusively on ground-truth completion tokens and the trailing stop token.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence

IGNORE_INDEX = -100
RESPONSE_DELIMITER = "### Response:\n"
EOT_TOKEN = "<|eot_id|>"


def build_token_ids(prompt: str, completion: str, tok: Any, max_length: int) -> Dict[str, List[int]]:
    """Tokenize one (prompt, completion) pair with strict completion-only labels.

    Returns a dict with ``input_ids``, ``attention_mask``, and ``labels`` where
    every prompt token (incl. BOS and the response delimiter) is set to
    ``IGNORE_INDEX`` and only completion tokens (incl. ``<|eot_id|>``) carry the
    supervision signal.
    """
    # add_special_tokens=False: we control BOS ourselves and do NOT auto-append
    # EOS. The trailing <|eot_id|> already lives inside `completion`, where it is
    # recognized as a single added-special token.
    prompt_ids: List[int] = list(tok.encode(prompt, add_special_tokens=False))
    completion_ids: List[int] = list(tok.encode(completion, add_special_tokens=False))

    # Match inference-time tokenization by prepending the BOS token.
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None:
        prompt_ids = [bos] + prompt_ids

    # The completion (loss target) MUST fit entirely within max_length. Our data
    # has max completion ~150 tokens, so against any reasonable max_length (>=256)
    # this invariant holds; we assert it to fail loudly rather than silently
    # corrupt the supervision target.
    assert len(completion_ids) < max_length, (
        f"Completion ({len(completion_ids)} tokens) does not fit in max_length="
        f"{max_length}; cannot preserve the loss target. Raise max_length."
    )

    # Left-truncate the PROMPT only, keeping its tail (delimiter + context).
    overflow = (len(prompt_ids) + len(completion_ids)) - max_length
    if overflow > 0:
        prompt_ids = prompt_ids[overflow:]

    input_ids = prompt_ids + completion_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)
    attention_mask = [1] * len(input_ids)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


@dataclass
class RightPadCollator:
    """Pad ``input_ids`` / ``attention_mask`` / ``labels`` to the batch max length.

    Right-padding (required for decoder-only causal-LM training). Labels are
    padded with ``IGNORE_INDEX`` so padding never contributes to the loss.
    """

    pad_token_id: int

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> Dict[str, Any]:
        import torch  # local import keeps the module importable on CPU/test rigs

        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            ids = list(f["input_ids"])
            lab = list(f["labels"])
            attn = list(f["attention_mask"])
            pad = maxlen - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)
            attention_mask.append(attn + [0] * pad)
            labels.append(lab + [IGNORE_INDEX] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def verify_loss_masking(
    tok: Any,
    max_length: int,
    samples: Sequence[Mapping[str, str]],
    show: int = 1,
) -> None:
    """Verify on sample records that labels are masked up to the response delimiter."""
    sample_list = [samples[i] for i in range(min(len(samples), max(1, show)))]
    for k, ex in enumerate(sample_list):
        feat = build_token_ids(ex["prompt"], ex["completion"], tok, max_length)
        ids = feat["input_ids"]
        labels = feat["labels"]

        masked_pos = [i for i, l in enumerate(labels) if l == IGNORE_INDEX]
        loss_pos = [i for i, l in enumerate(labels) if l != IGNORE_INDEX]

        assert masked_pos, "No masked (prompt) tokens found — loss would leak into the prompt."
        assert loss_pos, "No supervised tokens found — there is nothing to train on."
        # Two contiguous blocks: every masked index precedes every loss index.
        assert masked_pos[-1] < loss_pos[0], (
            "Labels are not a clean prompt(-100)→completion(supervised) split; "
            "loss would be computed on prompt tokens."
        )

        loss_ids = [ids[i] for i in loss_pos]
        masked_ids = [ids[i] for i in masked_pos]
        loss_decoded = tok.decode(loss_ids)
        masked_decoded = tok.decode(masked_ids)

        # The supervised span must equal the completion verbatim (incl. EOT).
        assert loss_decoded.strip() == ex["completion"].strip(), (
            f"Supervised span does not match completion.\n"
            f"  expected: {ex['completion']!r}\n  got:      {loss_decoded!r}"
        )
        # The stop token must be inside the supervised region, not masked.
        assert EOT_TOKEN in loss_decoded, "The <|eot_id|> stop token is masked out — model would never learn to stop."
        # The masked region must terminate exactly at the response delimiter.
        assert masked_decoded.rstrip().endswith(RESPONSE_DELIMITER.rstrip()), (
            "Masked region does not end at the `### Response:` delimiter."
        )

        print(f"\n[sample {k}] tokens={len(ids)} (prompt/masked={len(masked_pos)}, "
              f"completion/supervised={len(loss_pos)})")
        print(f"  MASKED  (loss=-100) ...ends with: {REPRESENTATIVE_TAIL(masked_decoded)!r}")
        print(f"  LOSS    (supervised) = {loss_decoded!r}")

    print("\nPASS: prompt tokens -> -100; completion + <|eot_id|> supervised.\n" + "=" * 72 + "\n")


def REPRESENTATIVE_TAIL(text: str, n: int = 48) -> str:
    """Return the last ``n`` chars of ``text`` for compact logging."""
    return ("…" + text[-n:]) if len(text) > n else text
