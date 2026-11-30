# OpenAI-compatible provider adapter

Adds a provider adapter for any OpenAI chat-completions endpoint so sessions
recorded against one backend can be replayed against another for parity checks.

## What it implements

- `complete(messages, tools, temperature)` -> assistant message with `content` and `tool_calls`.
- Base URL and model from `CE_BASE_URL` / `CE_MODEL`, key from `CE_API_KEY`.
- 429 retry with exponential backoff, matching the harness behaviour for other providers.
- Deterministic at `temperature=0`, so replay fixtures compare cleanly.

## Parity evidence

Three recorded sessions (CLI refactor, test hardening, dependency bump) replayed
against the adapter:

| session | tool-call sequence | token delta |
| :--- | :--- | :--- |
| cli-refactor | identical | +1.4% |
| test-hardening | identical | -0.6% |
| dep-bump | identical | +0.9% |

Fixtures contain no secrets; the repo's redaction checker passes.

This adapter is worth 4 credit points; two donated sessions add 4 more, clearing
the 6-point co-authorship threshold for the next dataset release.
