## LLM feature principles
- AI proposes, code decides, people own the high-stakes calls, every miss becomes a test.
- Decisions that can be rules live in pure, tested functions; never in prompts.
- Every LLM output passes deterministic checks (schema, evidence, forbidden language, length) before use; retry once, then route to a person.
- One validation function parses raw input; rules read typed values only.
- LLM steps get evals (evals/*.jsonl); the rules core gets unit tests.
- Untrusted input + private data + external action never together without a human or hard control.
- Model IDs and keys come from config/env, never source.
- For a new LLM feature, follow docs/swe-ai-builder.md phase by phase.
- For a system or architecture review, follow docs/system-review.md.
