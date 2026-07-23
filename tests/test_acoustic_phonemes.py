"""Offline tests for the acoustic-phoneme pipeline (Direction B).

These do NOT need audio or the Wav2Vec2 model — they verify the prompt schema,
the espeak->ARPABET conversion, and (the important one) that the grouped split is
reproducible across processes with different PYTHONHASHSEED (the latent bug in
prepare_dataset.py that made the old val.jsonl non-reproducible).

Run:  ``python scripts/test_acoustic_phonemes.py``
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from acoustic_phonemes import (  # noqa: E402
    ESPEAK_TO_ARPABET,
    build_completion,
    build_example,
    build_prompt,
    deterministic_split,
    load_annotation_rows,
    normalize_phonemes,
    to_arpabet,
)

REPO = Path(__file__).resolve().parent.parent
CSV = REPO / "data" / "zixuan-annotation-sheet-phonemes.csv"
VAL_JSONL = REPO / "data" / "val.jsonl"


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail and not cond else ""))
    if not cond:
        raise AssertionError(name)


def test_prompt_template_byte_identical():
    print("\n[1/4] prompt template byte-identical to existing val.jsonl")
    ok = True
    n = 0
    with open(VAL_JSONL) as f:
        for line in f:
            d = json.loads(line)
            # recover (hyp, phon) then rebuild and compare
            body = d["prompt"].split("### Best-hypothesis:\n", 1)[1]
            hyp, rest = body.split("\n\n### Phonetic Pronunciation:\n/", 1)
            phon = rest.rsplit("/\n\n### Response:\n", 1)[0]
            recon = build_prompt(hyp, phon)
            n += 1
            if recon != d["prompt"]:
                ok = False
                break
    check(f"all {n} val.jsonl prompts reconstruct byte-identically", ok)
    check("completion format", build_completion("wake me up") == "wake me up<|eot_id|>")
    # build_example round-trips
    ex = build_example({"hypothesis_norm": "a", "norm_trans": "b"}, "P IY1")
    check("build_example has prompt+completion", set(ex) == {"prompt", "completion"})


def test_arpabet_conversion():
    print("\n[2/4] espeak -> ARPABET conversion")
    cases = {
        "p t k": "P T K",
        "tʃ": "CH",
        "dʒ": "JH",
        "eɪ": "EY",
        "aɪ": "AY",
        "ɔɪ": "OY",
        "h ɛ l oʊ": "HH EH L OW",
        "θ ɪ ŋ": "TH IH NG",
        "w eɪ k": "W EY K",
        "| _ |": "",            # boundaries/non-phonemes dropped
        "ß ʞ": "ß ʞ",          # unknown -> passthrough (vocab gaps visible)
    }
    for src, want in cases.items():
        got = to_arpabet(src)
        check(f"to_arpabet({src!r}) == {want!r}", got == want, f"got {got!r}")
    # greedy multi-char prefix: "tʃeɪ" should be CH EY
    check("greedy multi-char token split", to_arpabet("tʃeɪ") == "CH EY", f"got {to_arpabet('tʃeɪ')!r}")
    # normalize_phonemes both modes
    check("normalize raw mode", normalize_phonemes("a|b  c", fmt="raw") == "a b c")
    check("normalize arpabet mode", normalize_phonemes("tʃ eɪ", fmt="arpabet") == "CH EY")
    check("table covers core English consonants",
          all(k in ESPEAK_TO_ARPABET for k in ["p", "t", "k", "b", "d", "g", "s", "z", "m", "n", "l", "r"]))


def test_split_no_leakage_and_shape():
    print("\n[3/4] split shape + no utterance leakage (within-process)")
    rows = load_annotation_rows(str(CSV))
    train, val = deterministic_split(rows, val_ratio=0.1, seed=42)
    check("both splits non-empty", len(train) > 0 and len(val) > 0)
    check("row count preserved", len(train) + len(val) == len(rows),
          f"{len(train)}+{len(val)} != {len(rows)}")
    train_ids = {r["utterance_id"] for r in train}
    val_ids = {r["utterance_id"] for r in val}
    check("no utterance_id leakage train<->val", train_ids.isdisjoint(val_ids))
    check("val partition near 10%", abs(len(val_ids) / len(train_ids | val_ids) - 0.1) < 0.02,
          f"val frac={len(val_ids)/(len(train_ids|val_ids)):.3f}")
    # determinism within process
    train2, val2 = deterministic_split(rows, val_ratio=0.1, seed=42)
    check("within-process determinism", val == val2)


def test_split_reproducible_across_hashseed():
    print("\n[4/4] split reproducible across PYTHONHASHSEED (the bug we fixed)")
    snippet = (
        "import sys; sys.path.insert(0, r'%s'); "
        "from acoustic_phonemes import deterministic_split, load_annotation_rows; "
        "rows = load_annotation_rows(r'%s'); "
        "_, val = deterministic_split(rows, 0.1, 42); "
        "import json; print(json.dumps(sorted(r['utterance_id'] for r in val)))"
        % (str(REPO / "scripts"), str(CSV))
    )
    env = dict(os.environ)
    results = []
    for hs in ("0", "1", "12345"):
        env["PYTHONHASHSEED"] = hs
        out = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, env=env)
        if out.returncode != 0:
            check(f"subprocess hashseed={hs} ran clean", False, out.stderr[:300])
            return
        results.append(out.stdout.strip())
    check("val utterance set identical across hashseeds 0/1/12345",
          len(set(results)) == 1, f"got {len(set(results))} distinct partitions")


def main():
    test_prompt_template_byte_identical()
    test_arpabet_conversion()
    test_split_no_leakage_and_shape()
    test_split_reproducible_across_hashseed()
    print("\n" + "=" * 60)
    print("ALL ACOUSTIC-PHONEME CHECKS PASSED.")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"\n*** CHECK FAILED: {e} ***", file=sys.stderr)
        sys.exit(1)
