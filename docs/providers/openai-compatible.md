# Generic OpenAI-compatible provider

ContextEcho's `TargetClient` can replay a recorded session against any endpoint that implements the OpenAI chat-completions API, including compatible hosted gateways and self-hosted inference servers.

## Configuration

Set the endpoint and credential, then select the provider in the existing harness:

```bash
export CE_API_KEY="..."
export CE_BASE_URL="https://your-endpoint.example/v1"
export CE_TOKEN_PARAMETER="max_tokens" # or max_completion_tokens for endpoints requiring it
```

`CE_BASE_URL` is optional and defaults to `https://api.openai.com/v1`. It must use `http://` or `https://`; trailing slashes are removed. The model identifier is passed through the existing `model_id` argument, so there is no second model setting to keep in sync.

Select `provider="openai_compatible"` when constructing `TargetClient`. `CE_TOKEN_PARAMETER` defaults to `max_tokens`; set it to `max_completion_tokens` for compatible endpoints requiring that field. Only the selected field is sent, and the requested token ceiling is preserved regardless of the model name. URLs containing userinfo, query parameters or fragments are rejected.

The provider uses the same `TargetResponse` normalization and `_step_openai` tool-call path as the existing OpenAI-compatible vendors. It does not introduce a separate replay runtime or bypass the harness's retry, cost-tracking or session logic.

## Offline verification

`tests/test_openai_compatible.py` replaces the OpenAI SDK with a recording stub and verifies:

- the provider is declared in `ProviderName`;
- a missing `CE_API_KEY` fails with a named error;
- configured credentials and base URL are forwarded;
- the default base URL is correct;
- malformed base URLs are rejected; and
- the provider dispatches through the existing OpenAI tool-call path;
- the selected token parameter is the only one sent, with and without tools;
- a mocked tool-use/result round trip preserves IDs, arguments, response usage and cost-tracker records.

These tests require no provider credentials and make no network calls. A live replay against a specific endpoint remains endpoint- and model-dependent and should be reported separately from the offline adapter tests.

### Replay integrity

The generic adapter rejects malformed JSON, non-object tool arguments, duplicate
JSON keys, non-standard JSON constants, overflowing JSON exponents (including nested values),
and missing or duplicate tool-call IDs.
These are protocol errors, not empty argument objects or successful replay actions.
The stricter normalization is limited to the generic adapter; existing provider
behavior is unchanged. Offline regression tests exercise both the parser and the
actual response normalization path.

### Evidence correction for upstream PR #11

The original upstream PR description lists three numerical live-replay token deltas and claims identical tool-call sequences. Those numbers are not supported by the offline recording-SDK tests in this branch and are withdrawn pending reproducible live runs. The actual implementation lives in `harness/clients.py`, not `src/providers/openai_compatible.py`.

No donation acceptance, redaction-check result for a donated session, awarded credit, or authorship eligibility is claimed here. Provider-adapter credit is subject to the upstream contribution policy, a parity check, review, and merge.
