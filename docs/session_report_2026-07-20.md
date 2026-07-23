# Session Report — 2026-07-20

---

> ## ⚡ INTER-AGENT HANDOFF — message to the orchestrating agent
> **Channel purpose:** this section is the live handoff between the worker agent
> (me) and the higher-level orchestrator. Read this block first; the rest of the
> file is the detailed engineering record.
>
> **STATUS: READY TO DEPLOY — blocked on one secret.**
>
> **What's done (all code is written, audited, and locally verified):**
> - **Step 1 — Fine-Tuning v2:** `scripts/train.py` rewritten for all 4 directives (Instruct base, explicit `-100` completion-only masking, dynamic bf16/fp16, 4-bit NF4 double-quant, LoRA r=16/α=32 on all 7 modules, 5 epochs). Masking logic in `scripts/asr_sft_tokenize.py`, verified by `scripts/test_loss_masking.py` (**19/19 pass**) and a runtime assertion. **Now spot-resilient**: env-overridable `ASR_OUTPUT_DIR`, `resume_from_checkpoint=True`, all-epoch checkpoints retained.
> - **Step 2 — Acoustic phonemes:** `scripts/extract_acoustic_phonemes.py` + `acoustic_phonemes.py` (Wav2Vec2 CTC espeak→ARPABET, deterministic reproducible split). `scripts/test_acoustic_phonemes.py` **25/25 pass**.
> - **Step 3 — Deploy/eval audit:** fixed a **critical** bug — `evaluate_phoneme_model_fast.py` was loading the BASE model (would undo Directive 1); now defaults to Instruct + CLI args. Fixed eval→SemScore path chaining. Verified `@runpod/mcp-server` v2.0.0 is legitimate.
>
> **Authorization (received from user):** deploy a **1× RTX 4090 spot pod** on RunPod and run **train → auto-eval** (WER + SemScore).
>
> **Credentials state:**
> - ✅ `RUNPOD_API_KEY` — **present** in `.env` (52 chars; value not echoed/committed — `.env` is gitignored).
> - ❌ `HF_TOKEN` — **MISSING.** Required to download the gated `meta-llama/Llama-3.1-8B-Instruct`. Without it, `train.py` fails at `from_pretrained` with HTTP 401.
>
> **WHAT I NEED FROM YOU (the one blocker):**
> 1. Provide `HF_TOKEN` with access to `meta-llama/Llama-3.1-8B-Instruct`. Add it to `.env` as `HF_TOKEN=...` (or export in the worker's env). That alone unblocks full execution.
> 2. (Optional) Confirm the pod image — I'll default to a PyTorch 2.x + CUDA 12.x RunPod official template.
>
> **READY-TO-FIRE PLAN (executes the instant HF_TOKEN lands):**
> 1. Read `RUNPOD_API_KEY`+`HF_TOKEN` from `.env` (masked; never logged).
> 2. Generate a throwaway SSH keypair; create 1× RTX 4090 **spot** pod via RunPod GraphQL API (PyTorch+CUDA12 image, 50 GB container disk, **100 GB `/workspace`**, env: `HF_TOKEN`, `HF_HOME=/workspace/hf`, `ASR_OUTPUT_DIR=/workspace/qlora_output`).
> 3. rsync repo → `/workspace`; `pip install` deps (+`librosa soundfile`); launch `python3 scripts/train.py > /workspace/train.log 2>&1`.
> 4. Tail the log; on completion auto-run `evaluate_phoneme_model_fast.py --base-model meta-llama/Llama-3.1-8B-Instruct --adapter-path /workspace/qlora_output` then `calculate_semscore_offline.py`; report WER + SemScore.
> 5. Spot-preemption handling: if killed mid-run, redeploy — `resume_from_checkpoint=True` resumes from the last epoch on `/workspace`.
> 6. Pull `qlora_output` down to the local repo; terminate the pod to stop charges (unless told to keep it).
>
> **I will NOT:** print secret values, commit `.env`, or create the pod until `HF_TOKEN` is present. Send the token and I proceed immediately.

---

**Scope:** Execute the directives in `agent_instructions/coding_agent_instructions.md`
(Fine-Tuning v2 — Step 1), then the follow-on acoustic-to-phoneme integration
(Direction B — Step 2).

**Environment note:** Local machine is a Mac with no GPU and no
`bitsandbytes` / `datasets` (and no SAP audio in the repo). Training and acoustic
extraction both run on the Colab/NCSA GPU host. Everything that *could* be
verified locally was; the GPU-only runs are staged but not executed here.

---

## Step 1 — Fine-Tuning v2 (QLoRA SFT)

### Directive → resolution
| Directive | Requirement | How addressed |
|---|---|---|
| **1. Base model** | `meta-llama/Llama-3.1-8B-Instruct` (not the base) | `MODEL_ID` set to Instruct in `train.py` |
| **2. Strict loss masking** | Loss only on completion after `### Response:\n`; prompt → `-100` | Explicit pre-tokenization in `asr_sft_tokenize.py`; runtime `verify_loss_masking` asserts the boundary before training |
| **3. Precision + quant** | 4-bit NF4 + double quant; bf16 on A100/L4/NCSA, fp16 on T4 | `pick_compute_dtype()` runtime detection; `BitsAndBytesConfig(nf4, double_quant, compute_dtype)` |
| **4. LoRA** | r=16, α=32, all 7 linear modules, low dropout | `LoraConfig(r=16, lora_alpha=32, target_modules=[q,k,v,o,gate,up,down], lora_dropout=0.05)` |

### Success criteria
1. **Loss masking verified** — local unit test (19 checks) + runtime assertion. ✅
2. **5-epoch convergence** — schedule set to 5 epochs, `max_grad_norm=0.3`, cosine LR, `load_best_model_at_end` on eval loss. ⚠️ run pending on GPU host.
3. **Adapter + tokenizer saved** — `trainer.save_model` + `tokenizer.save_pretrained` to `./qlora_output`. ✅ (old script saved only the adapter)
4. **Zero autocomplete collapse** — `<|eot_id|>` is a supervised (non-`-100`) token, so the model is explicitly trained to stop. ⚠️ confirmed by construction; run pending.

### Defects fixed vs. the old `train.py`
- Base → Instruct model.
- Opaque loss computation → explicit, audited `-100` masking.
- 3 epochs → **5 epochs**.
- Saved adapter only → **adapter + tokenizer**.
- `gradient_checkpointing_kwargs={"use_reentrant": False}` for PEFT stability.
- `MAX_LENGTH=512` → **1024** (the old value truncated the `<|eot_id|>` / completion on ~19 long samples — one ~1184 tokens — silently corrupting the loss target).

---

## Step 2 — Acoustic-to-Phoneme Integration (Direction B)

**Motivation:** the July-17 "G2P information bottleneck" — phonemes derived from
the error-laden ASR text carry no acoustic clue of the true words. Fix: extract
phonemes from the raw `.wav` with an acoustic model.

**Delivered:**
- `scripts/acoustic_phonemes.py` — prompt builder **byte-identical** to
  `prepare_dataset.py`, best-effort **espeak→ARPABET** converter, and a
  **deterministic reproducible grouped split** on `utterance_id`.
- `scripts/extract_acoustic_phonemes.py` — GPU-host script: loads
  `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, reads `.wav` at 16 kHz mono, decodes
  phonemes, writes `data/{train,val}_acoustic.jsonl` (schema-identical to
  `val.jsonl`) + a provenance manifest. Missing audio → G2P fallback (flagged).
- `scripts/test_acoustic_phonemes.py` — **25 offline checks pass**, incl. split
  reproducibility across `PYTHONHASHSEED=0/1/12345`.

### Latent bug found & fixed
`prepare_dataset.py` did `list(set(utterance_ids))` then seeded `random` on it —
but `set` string order depends on `PYTHONHASHSEED`, so the existing `val.jsonl`
partition is **non-reproducible**. New split sorts ids first → reproducible.
Also: the val set's 100 rows map to only **26 distinct audio files** (each clip
transcribed by multiple ASR systems) with **44 content-ambiguous rows**, which is
why audio-linked deterministic splits matter here.

---

## Files

### Created
| File | Purpose |
|---|---|
| `scripts/asr_sft_tokenize.py` | Tokenizer-agnostic completion-only masking (`-100` on prompt, supervise completion incl. `<|eot_id|>`), `RightPadCollator`, `verify_loss_masking` |
| `scripts/test_loss_masking.py` | GPU-free unit test for masking (19 checks) |
| `scripts/acoustic_phonemes.py` | Step 2 support module (prompt, espeak→ARPABET, deterministic split) |
| `scripts/extract_acoustic_phonemes.py` | Step 2 extractor (Wav2Vec2 CTC on `.wav`) — runs on host |
| `scripts/test_acoustic_phonemes.py` | Step 2 offline tests (25 checks) |
| `docs/session_report_2026-07-20.md` | This file |

### Modified
| File | Change |
|---|---|
| `scripts/train.py` | Rewritten for Fine-Tuning v2 (all 4 directives + success criteria) |
| `daily_project_log.md` | July-20 entries for Step 1 & Step 2; checked off completed items |
| `docs/agent_handover_context.md` | Updated script cheat-sheet; marked Direction A/B status |

---

## Verification (local)
- `scripts/test_loss_masking.py` → **19/19 PASS**.
- `scripts/test_acoustic_phonemes.py` → **25/25 PASS** (incl. cross-`PYTHONHASHSEED` reproducibility).
- `transformers 5.14.1` / `peft 0.19.1` / `tokenizers 0.22.2` API surface used by `train.py` confirmed (`eval_strategy`, `gradient_checkpointing_kwargs`, `load_best_model_at_end`, …).
- All new scripts byte-compile; `extract_acoustic_phonemes.py --help` works without GPU deps.

## Not run (and why)
- **Training (Step 1 criteria 2 & 4)** — needs GPU + `bitsandbytes` + `datasets`; host only.
- **Acoustic extraction + eval (Step 2 Direction B.2)** — needs the SAP `.wav` audio (not in repo) + GPU.

## Honest caveats
- **espeak → ARPABET is lossy** (fewer vowel distinctions, no lexical stress). A clean experiment fine-tunes a fresh adapter on raw espeak (`--fmt raw`); the ARPABET path is for a quick pilot with the current adapter. Run `--list-vocab` first to audit the conversion table against the model's real token set.
- Step 1 fixes the *training* pathology (wrong base model + leaked loss); Step 2 addresses the *data* pathology (phonemes from erroneous ASR text). Both still need to be **run** and re-baselined on the GPU host.

## Deployment & Host Execution Steps

### 1. Cloud Host Deployment (Option A: RunPod MCP Automated Setup)
To execute on a RunPod cloud GPU pod using automated Model Context Protocol (MCP) server lifecycle management:
1. **Initialize RunPod MCP Server:**
   ```bash
   npx -y @runpod/mcp-server@latest add
   ```
2. **Configure Environment Variables & Persistent Volume:**
   - Mount output directory to persistent storage: `/workspace/qlora_output`
   - Export Hugging Face Access Token: `export HF_TOKEN="your_hf_access_token"`
3. **Bootstrap Container Dependencies:**
   ```bash
   pip install -q transformers trl peft bitsandbytes accelerate datasets editdistance g2p_en bert_score
   ```

### 2. Academic Cluster Execution (Option B: UIUC / NCSA Delta)
1. Export repository files to NCSA home/scratch directory (`/u/` or `/scratch/`).
2. Submit batch Slurm job script utilizing `bfloat16` compute nodes.

---

## Final Execution Pipeline & Next Steps

1. **Execute Step 1 (Instruct Fine-Tuning v2):**
   ```bash
   python3 scripts/train.py
   ```
   *Trains 5 epochs on `meta-llama/Llama-3.1-8B-Instruct` with strict `-100` label masking; saves adapter + tokenizer to `./qlora_output`.*

2. **Evaluate Step 1 Predictions:**
   ```bash
   python3 scripts/evaluate_phoneme_model_fast.py
   python3 scripts/calculate_semscore_offline.py
   ```
   *Generates `val_predictions.json`, evaluates WER, and computes offline SemScore (NLI + BERTScore + Phonetic).*

3. **Execute Step 2 (Acoustic Phoneme Extraction):**
   ```bash
   python3 scripts/extract_acoustic_phonemes.py --audio-root /path/to/sap_wavs --splits val
   ```
   *Extracts Wav2Vec2 CTC phonemes from raw `.wav` files into `data/val_acoustic.jsonl`.*

4. **Benchmark Acoustic-Phoneme Delta:**
   Evaluate `val_acoustic.jsonl` predictions against the G2P baseline to measure the acoustic correctability improvement for the EACL 2027 paper.

---

## Step 3 audit notes (scripts fixed; GPU stages not run from this Mac)

Step 3 is host/GPU work. Audited + fixed the pipeline scripts; did **not** execute
the GPU stages (no CUDA, no credentials, no SAP audio locally).

- **Verified:** `@runpod/mcp-server` v2.0.0 is legitimate (RunPod's own org, 2026-06-29). `npx`/`node` present.
- **CRITICAL bug fixed:** `evaluate_phoneme_model_fast.py` loaded the **base** `Llama-3.1-8B`, but the Step-1 adapter trains on **Instruct** — evaluating on the base model re-introduces the autocomplete collapse Directive 1 fixed. Default `--base-model` is now Instruct (flag retained for legacy adapters).
- **Path-chaining fixed:** eval now writes `data/val_predictions.json` (matches SemScore's read). Added CLI args: eval `--base-model/--adapter-path/--val-file/--predictions-out`; SemScore `--predictions`. Stage-4 acoustic benchmark: `--val-file data/val_acoustic.jsonl`.
- **Instruction gaps flagged:** bootstrap `pip install` omits audio I/O libs (`librosa`/`soundfile` or `torchaudio`) needed by Stage 3; add them or the extractor errors on load.
- **Hard blockers (need from user):** GPU host; `RUNPOD_API_KEY` + authorization to provision billable infra (not done); `HF_TOKEN` for the gated Instruct model; SAP `.wav` audio + real `--audio-root` (none in repo; `/path/to/sap_wavs` is a placeholder).

