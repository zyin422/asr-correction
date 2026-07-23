---
name: telegram-sync
description: Sync and read project conversations from the Telegram group chat to obtain the latest context and project decisions.
---

# Telegram Sync Skill

This skill allows the agent to fetch and read the latest conversation messages from the project's Telegram group chat.

## Instructions for the Agent

1. **When to run this skill**:
   - Run this skill whenever the user asks for updates, mentions "Telegram", or when you need the latest project context or alignment decisions.
   - You can also run it at the start of a task to ensure your context is fully up-to-date.

2. **How to run the script**:
   - Execute the following command in the workspace directory:
     ```bash
     python3 sync_telegram.py "Bornali, Xiuwen and Zixuan (ASR correction project)"
     ```
   - *Note: Do not run this if you expect it to block for input, but since the session file `~/.telegram_creds/session.session` is already created and authenticated, this command will run instantly and complete in 1-2 seconds without prompting.*

3. **How to read the messages**:
   - Read the output file [telegram_messages.json](file:///Users/zixuan/agy2-projects/asr-correction/telegram_messages.json) in the workspace.
   - The file contains JSON-formatted messages sorted in reverse chronological order (newest first).
   - Use the conversations to understand recent requests, feedback, or task changes from collaborators.
