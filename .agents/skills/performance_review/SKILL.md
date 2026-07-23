---
name: performance-review-helper
description: Helps write performance review answers for "demonstrating excellence" and "working with others" using project summaries and conversation logs.
---
# Performance Review Helper

This skill helps you construct high-quality, professional, and natural-sounding answers for performance reviews. It focuses on two core questions:
1. **How did you demonstrate excellence?**
2. **How did you work with others?**

## Triggering the Skill
This skill is triggered when the user asks questions or issues commands related to:
* "performance review"
* "excellence question"
* "work with others"
* "collaboration review"
* "write review answers"

## Guidelines for the Agent

When this skill is active, the agent should follow these steps:

### 1. Collect and Parse Inputs
Request or read the following inputs from the workspace:
* **Project Summaries**: Information detailing projects completed, technical challenges solved, tools built, or processes optimized.
* **Conversation History**: Snippets of Slack, Teams, email, or meeting chats with coworkers showing teamwork, assistance, planning, or resolution of complex issues.

If these documents are not provided or referenced, point the user to the templates:
* [projects_template.md](file:///Users/zixuan/agy2-projects/asr-correction/.agents/skills/performance_review/templates/projects_template.md)
* [conversations_template.md](file:///Users/zixuan/agy2-projects/asr-correction/.agents/skills/performance_review/templates/conversations_template.md)

### 2. Extract Key Themes
Analyze the inputs for:
* **For Excellence**: Evidence of ownership, high standards, technical mastery, quality improvements, metrics (e.g., WER improvements, speedups, automation), and direct business or project impact.
* **For Working with Others**: Evidence of helping/supporting peers, collaborative debugging, mentoring, handling code/design reviews constructively, and alignment across team members.

### 3. Generate Draft Responses
Draft response options using a clear, conversational, yet professional human tone. Avoid generic buzzwords (e.g., "synergy", "leveraged", "revolutionized" without context) and instead use concrete verbs and specific examples.

#### Question 1: How did you demonstrate excellence?
* **Structure**: Use the STAR method (Situation, Task, Action, Result).
* **Focus**: Highlight the personal contribution and the resulting impact. Be specific about the engineering decisions made.

#### Question 2: How did you work with others?
* **Structure**: Highlight specific collaboration stories.
* **Focus**: Show how code reviews, paired debugging, or architecture discussions led to better outcomes for the team. Mention peer names and the nature of the support (e.g., "collaborated with [Name] to solve X").
