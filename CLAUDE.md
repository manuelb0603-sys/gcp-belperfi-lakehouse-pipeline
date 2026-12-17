# Claude Code Instructions

Before working in this project, read `AGENTS.md` and `README.md`. For report-generation tasks, also read the current runtime guidance in `agent/prompts/personality.system.md`, `agent/prompts/ui.system.md`, `agent/prompts/financial-settings.md`, and `agent/prompts/validator.system.md`.

`AGENTS.md` is the shared, agent-neutral source of project context and conventions. Follow it alongside the task request. Do not assume you have access to prior VS Code/Copilot conversation history; rely on the checked-in project files for current requirements. Do not expose secrets from `config.json`.

The workflow frameworks live in `docs/swe-ai-builder.md` (new LLM features) and `docs/system-review.md` (system reviews), with matching skills in `.claude/skills/`. Queued and parked work is in `.private/change-list.md`.
