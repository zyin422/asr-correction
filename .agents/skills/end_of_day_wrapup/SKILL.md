---
name: end-of-day-wrapup
description: Perform end-of-day wrap-up by shutting down RunPod GPU pods to prevent billing, syncing Telegram chat messages, updating daily_project_log.md, updating agent_instructions/agent_handover.md, and creating a prompt for the next day.
---

# End-of-Day Wrap-Up Skill

This skill provides a standardized workflow for wrapping up daily research and development work on the ASR post-correction project.

## Workflow Instructions for the Agent

Follow these steps sequentially at the end of each work session:

---

### Step 1: 🔒 Infrastructure & Billing Safety (Terminate RunPod GPU Pods)
Always ensure no active GPU pods remain running overnight to avoid unexpected billing charges.
1. Run a script or GraphQL query using `RUNPOD_API_KEY` from `.env` to list active pods.
2. Call `podTerminate` for all running or paused pods on the account.
3. Confirm and report that **0 active pods remaining**.

---

### Step 2: 💬 Synchronize Team Communications (Telegram Sync)
Sync the latest messages from the team's Telegram group chat to maintain context alignment.
1. Run the Telegram sync command:
   ```bash
   python3 scripts/sync_telegram.py "Bornali, Xiuwen and Zixuan (ASR correction project)"
   ```
2. Read [telegram_messages.json](file:///Users/zixuan/agy2-projects/asr-correction/telegram_messages.json) to incorporate recent team requests, advisor feedback, or task updates.
3. If requested or appropriate, send a brief progress summary to the group chat.

---

### Step 3: 📅 Update Daily Project Log (`daily_project_log.md`)
Update [daily_project_log.md](file:///Users/zixuan/agy2-projects/asr-correction/daily_project_log.md) with a new section under today's date:
1. **Today's Activities:** Summarize engineering tasks, script refactoring, dataset preparation, and fine-tuning runs.
2. **Quantitative Results:** Include clean benchmark tables comparing Baseline ASR input vs. trained models (WER, SemScore, % improved, % preserved, % regressed).
3. **Scientific Takeaways:** Document diagnostic conclusions, hyperparameter insights, and paper submission progress (EACL 2027).

---

### Step 4: 🤝 Prepare Agent Handover Document (`agent_instructions/agent_handover.md`)
Update [agent_instructions/agent_handover.md](file:///Users/zixuan/agy2-projects/asr-correction/agent_instructions/agent_handover.md):
1. **Status Summary:** Summarize current milestone status, dataset sources, and completed experiments.
2. **Benchmark Results Table:** Include 3-way comparative benchmark tables.
3. **Key Findings & Code Optimizations:** Document hyperparameter settings (`lr`, `epochs`, `lora_r`, `lora_alpha`) and performance wins.
4. **Next Steps for Tomorrow:** List clear action items for the upcoming session.
5. **Copy-Pasteable Prompt for Tomorrow:** Include a formatted markdown block that the user can copy and paste to launch the next day's agent session seamlessly.

---

### Step 5: 💬 Final User Summary
Provide a clean, concise summary of the completed wrap-up actions in your final response to the user.
