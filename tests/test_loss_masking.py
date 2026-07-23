"""Offline unit test for the ASR SFT loss-masking logic (Directive 2).

The masking code in ``asr_sft_tokenize.py`` is tokenizer-agnostic, so we can
validate it on a laptop WITHOUT the gated 8B weights by training a small
byte-level BPE tokenizer from scratch (via the bundled ``tokenizers`` library)
and registering the Llama-3 schema tokens ``<|begin_of_text|>`` and
``<|eot_id|>`` as added special tokens. This reproduces the property that
matters: ``<|eot_id|>`` inside the completion must tokenize as a SINGLE id and
land in the supervised labels, while every prompt token (instructions,
best-hypothesis, phonemes, the ``### Response:\\n`` delimiter, and BOS) must be
masked to -100.

Run:  ``python scripts/test_loss_masking.py``
"""
import json
import sys
from pathlib import Path

# Make scripts/ importable when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast

from asr_sft_tokenize import (  # noqa: E402  (import after sys.path tweak)
    IGNORE_INDEX,
    RightPadCollator,
    build_token_ids,
    verify_loss_masking,
)

EOT = "<|eot_id|>"
BOS = "<|begin_of_text|>"
PAD = "<|pad|>"
DELIM = "### Response:\n"


def build_test_tokenizer(corpus):
    """A small byte-level BPE tokenizer that mimics Llama-3's relevant behavior."""
    raw = Tokenizer(BPE(unk_token="<unk>"))
    raw.pre_tokenizer = ByteLevel(add_prefix_space=True)
    raw.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=400,
        special_tokens=["<unk>", BOS, EOT, PAD],
    )
    raw.train_from_iterator(corpus, trainer)
    hf = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token=BOS,
        eos_token=EOT,
        pad_token=PAD,
        unk_token="<unk>",
    )
    return hf


def load_real_samples(n=6):
    rows = []
    with open(Path(__file__).resolve().parent.parent / "data" / "train.jsonl") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail and not cond else ""))
    if not cond:
        raise AssertionError(name)


def main():
    samples = load_real_samples()
    corpus = []
    for s in samples:
        corpus.append(s["prompt"])
        corpus.append(s["completion"])
    # Add extra occurrences so <|eot_id|> and the delimiter get clean merges.
    corpus += [DELIM, EOT, "wake me up at 645 every day", "turn the tv to cbs"] * 5
    tok = build_test_tokenizer(corpus)

    print(f"\n[1/5] <|eot_id|> is a single special token")
    ids = tok("wake me up" + EOT, add_special_tokens=False)["input_ids"]
    eot_id = tok(EOT, add_special_tokens=False)["input_ids"]
    check("EOT tokenizes to exactly ONE id", len(eot_id) == 1, f"got {eot_id}")
    check("EOT appears as final single token", ids[-1] == eot_id[0])
    check("decode round-trips EOT text", tok.decode(ids).strip().endswith(EOT))

    print("\n[2/5] build_token_ids masking on real samples (via verify_loss_masking)")
    verify_loss_masking(tok, max_length=512, samples=samples, show=3)  # asserts internally

    print("[3/5] explicit boundary assertions on one sample")
    ex = samples[0]
    feat = build_token_ids(ex["prompt"], ex["completion"], tok, 512)
    ids = feat["input_ids"]; labels = feat["labels"]; attn = feat["attention_mask"]
    check("BOS is first token and is masked", ids[0] == tok.bos_token_id and labels[0] == IGNORE_INDEX)
    masked = [ids[i] for i, l in enumerate(labels) if l == IGNORE_INDEX]
    loss = [ids[i] for i, l in enumerate(labels) if l != IGNORE_INDEX]
    check("labels are two contiguous blocks (prompt-100 | completion)",
          labels == [IGNORE_INDEX] * len(masked) + loss)
    check("supervised span decodes to the completion",
          tok.decode(loss).strip() == ex["completion"].strip(),
          detail=f"got {tok.decode(loss)!r}")
    check("stop token <|eot_id|> is supervised (not -100)", EOT in tok.decode(loss))
    check("prompt instruction text is NOT in the supervised span",
          "best-hypotheses" not in tok.decode(loss))
    check("completion ground-truth is NOT in the masked span",
          ex["completion"].replace(EOT, "").strip() not in tok.decode(masked))
    check("masked span ends at the response delimiter",
          tok.decode(masked).rstrip().endswith(DELIM.rstrip()))
    check("attention_mask all-ones (no padding yet)", all(a == 1 for a in attn))

    print("\n[4/5] left-truncation: long prompt never drops the completion / EOT")
    # Build a deliberately huge prompt (spam the phoneme block) that overflows.
    big_prompt = ex["prompt"].replace(
        "/PHON/", " ".join(["AA B CH D EY F G"] * 80), 1
    ) if "/PHON/" in ex["prompt"] else ex["prompt"] + " noise " * 400
    # Guarantee overflow regardless of replacement hit:
    big_prompt = ex["prompt"][: ex["prompt"].find(DELIM)] + (" ZA XU QO " * 200) + DELIM
    small_max = 64  # forces prompt left-truncation; completion (~12 tok) still fits
    feat2 = build_token_ids(big_prompt, ex["completion"], tok, small_max)
    ids2 = feat2["input_ids"]; lab2 = feat2["labels"]
    check("sequence length respects max_length", len(ids2) <= small_max,
          detail=f"len={len(ids2)}")
    loss2 = [ids2[i] for i, l in enumerate(lab2) if l != IGNORE_INDEX]
    check("completion fully preserved after truncation",
          tok.decode(loss2).strip() == ex["completion"].strip(),
          detail=f"got {tok.decode(loss2)!r}")
    check("EOT still supervised after truncation", EOT in tok.decode(loss2))
    masked2 = [ids2[i] for i, l in enumerate(lab2) if l == IGNORE_INDEX]
    check("tail delimiter survives truncation",
          tok.decode(masked2).rstrip().endswith(DELIM.rstrip()))

    print("\n[5/5] RightPadCollator pads right with -100 labels and 0 attention")
    f1 = build_token_ids(samples[0]["prompt"], samples[0]["completion"], tok, 512)
    f2 = build_token_ids(samples[1]["prompt"], samples[1]["completion"], tok, 512)
    coll = RightPadCollator(pad_token_id=tok.pad_token_id)
    batch = coll([f1, f2])
    maxlen = max(len(f1["input_ids"]), len(f2["input_ids"]))
    check("batch padded to shared length", tuple(batch["input_ids"].shape) == (2, maxlen))
    # The shorter row's padding positions must be: pad id, attn 0, label -100.
    shorter = 0 if len(f1["input_ids"]) < len(f2["input_ids"]) else 1
    longer = 1 - shorter
    slen = len([f1, f2][shorter]["input_ids"])
    pad_ids = batch["input_ids"][shorter][slen:].tolist()
    pad_attn = batch["attention_mask"][shorter][slen:].tolist()
    pad_lab = batch["labels"][shorter][slen:].tolist()
    check("padding input_ids are pad_token_id",
          all(x == tok.pad_token_id for x in pad_ids) and len(pad_ids) == maxlen - slen)
    check("padding attention_mask is 0", all(x == 0 for x in pad_attn))
    check("padding labels are -100 (no loss on pad)", all(x == IGNORE_INDEX for x in pad_lab))
    check("the longer row has no padding", batch["attention_mask"][longer].tolist() == [1] * maxlen)
    # The non-pad region of the shorter row must be unchanged.
    check("non-pad region of shorter row intact",
          batch["input_ids"][shorter][:slen].tolist() == [f1, f2][shorter]["input_ids"])

    print("\n" + "=" * 60)
    print("ALL MASKING CHECKS PASSED — Directive 2 verified.")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"\n*** CHECK FAILED: {e} ***", file=sys.stderr)
        sys.exit(1)
