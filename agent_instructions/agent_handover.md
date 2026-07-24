# Project Handover Summary — July 24, 2026

## Status & Key Milestones
- **Target Venue:** EACL 2027 paper submission (August 3, 2026).
- **GitHub Repository:** [https://github.com/zyin422/asr-correction](https://github.com/zyin422/asr-correction) (Branch `main`, attributed to `zyin422`).
- **RunPod GPU Status:** 0 Active Pods (All GPU pods cleanly terminated).
- **Telegram Synced:** 152 messages synced (`data/telegram_messages.json`).
- **Completed Milestones:**
  1. Streamlined repository layout (11 core scripts in `scripts/`, 2 unit test suites in `tests/`).
  2. Published public GitHub repository for experiment replication.
  3. Lazy-loaded G2P engine in `scripts/calculate_semscore.py` and verified all 5 `README.md` replication commands on CPU.
  4. Analysis of 1,000-row Human Annotation Dataset across 4 ASR systems (`sys1` Whisper-Base, `sys2` Whisper-FT, `sys3` Parakeet, `sys4` Canary).

---

## Research Track Archive: Phoneme-Assisted Post-Correction (Model B)

### Key Findings:
1. **Macro WER Distortion vs Flat Median WER:**
   - Average WER dropped from **78.33% to 46.41%**, but **Median WER remained flat at 16.67%**.
   - The drop in mean WER was driven exclusively by **13 outlier samples** (WER > 300%) being truncated.
   - On a sentence level, 67% of samples were unchanged, 13% improved, and 20% regressed.
2. **ASR Model Disparity Audit (`zixuan-annotation-sheet-phonemes.csv`):**
   - `sys2` (`whisper-large-v2-ft`): **26.65% Mean WER | 8.33% Median WER | 40.8% Exact Match** (Best overall ASR baseline).
   - `sys1` (`whisper-large-v2` base): 39.84% Mean WER | 14.29% Median WER | 28.8% Exact Match.
   - `sys3` (`parakeet-tdt-0.6b-v2`): 38.96% Mean WER | 20.29% Median WER | 18.0% Exact Match.
   - `sys4` (`canary-qwen-2.5b`): 50.77% Mean WER | 20.00% Median WER | 22.4% Exact Match.
3. **Reason for Archiving Phoneme Track:**
   - Single G2P prompts failed to leverage the strong `sys2` (Whisper-FT) baseline (8.33% median WER), leading to passive copy-bias.
   - Removed ungrounded acoustic models that lacked true `.wav` audio binaries.

---

## Benchmark Archive (100 Validation Samples)

| Condition / Model | Average WER | Median WER | Avg SemScore | Improved Cases | Preserved Cases | Regressed Cases |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncorrected ASR Input (`sys1`)** | **78.33%** | **16.67%** | **0.7029** | — | — | — |
| **Model A: Text-Only Fine-Tuned** | **52.19%** | **16.67%** | **0.6790** | 12 (12.0%) | 62 (62.0%) | 26 (26.0%) |
| **Model B: G2P Phoneme-Assisted** | **46.41%** | **16.67%** | **0.7033** | 13 (13.0%) | 67 (67.0%) | 20 (20.0%) |

---

## Next Steps for Tomorrow

1. Focus analysis on short utterance (1-5 word) intent preservation.
2. Conduct qualitative error analysis on human annotation guidelines options.
3. Draft Section 4 (Experiments & Results) for EACL 2027 paper submission.

---

## Copy-Pasteable Prompt for Next Agent Session

```markdown
Hi Agent! Please resume work on the ASR post-correction project for the EACL 2027 paper submission.

### Context & Milestone Status:
1. Review `agent_instructions/agent_handover.md` and `daily_project_log.md`.
2. Public GitHub repository is active at https://github.com/zyin422/asr-correction.
3. All GPU pods are currently terminated (0 active pods).
4. Goal: Analyze short utterance intent preservation (1-5 word commands) and begin drafting Section 4 (Experiments & Results) for EACL 2027.
```
