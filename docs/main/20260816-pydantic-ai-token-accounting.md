# Pydantic AI Token Accounting (2.27.0)

## Context

Investigate how Pydantic AI tracks and limits token use for this repository's locked `pydantic-ai==2.27.0`. The answer must distinguish model-provider measurement from framework aggregation, explain what each counter includes, and state when a configured budget can stop a run before billing.

## Findings

`pydantic-ai==2.27.0` receives usage from the model provider for each completed model request. `RequestUsage.extract()` delegates provider-specific parsing to `genai-prices`; if extraction fails for every provider fallback, it returns a zero-valued usage object rather than estimating tokens. The framework's `RunUsage.incr()` then sums numeric fields, cost when known, and `details` across the model requests of this run. Tools do not have their own provider-token usage; their result is charged only when the next model request includes it.

`RunUsage` exposes `requests`, successful `tool_calls`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `input_audio_tokens`, `cache_audio_read_tokens`, `output_audio_tokens`, provider `details`, and best-effort USD `cost`. `total_tokens` is exactly `input_tokens + output_tokens`. Input is an inclusive bucket: cache reads, cache writes, and input audio are already contained in `input_tokens`; audio output is already in `output_tokens`. Sum only `input_tokens + output_tokens`, never those child fields again. Cost is `None` when `genai-prices` has no usable rate, so it cannot serve as a guaranteed budget.

Access the cumulative object through `AgentRunResult.usage` after `run()`, `AgentRun.usage` during `agent.iter()`, or a streaming result's `usage`. Usage is run-scoped. Passing `message_history` into the next run does not carry the prior run's accumulated usage automatically; pass `usage=previous_result.usage` when a cross-turn budget must include earlier runs. The next provider response still reports and charges the full context sent for that next request.

`UsageLimits` is checked at three points. Before dispatching the next request, `check_before_request` (`usage.py:492`) validates `request_limit`, and re-validates the cumulative `input_tokens_limit`, `total_tokens_limit`, and `cost_limit` against usage accumulated so far. After each response, `_append_response` (`_agent_graph.py:1766-1774`) increments the run usage, then `check_tokens` enforces `input_tokens_limit`, `output_tokens_limit`, and `total_tokens_limit`, `check_cost` enforces `cost_limit`, and `check_per_request_input_tokens` bounds that response's `input_tokens`. Token limits therefore trip after the response that first crosses them arrives, so that crossing request is already billed; the pre-request cumulative check only stops the *following* request. `per_request_input_tokens_limit` (`usage.py:439`) bounds one request's full input size, including cached prefixes. With `count_tokens_before_request=True`, `_prepare_request` (`_agent_graph.py:1583-1601`) calls `model.count_tokens()` before dispatch and enforces `per_request_input_tokens_limit` (and the cumulative `input_tokens_limit` via `check_before_request`) preflight; the installed docstring lists support only for Anthropic, Google, Bedrock Converse, and OpenAI Responses. Azure is not listed, so this repository must not assume preflight enforcement for its default Azure provider without verifying its selected transport.

The repository presently maps `MAX_REQUEST_LIMIT` and `MAX_TOTAL_TOKENS` to primary-run `UsageLimits`; `MAX_TOTAL_TOKENS` defaults to unset, so the normal primary path has no token ceiling unless configured. It does not set input, output, per-request, or cost limits. Child agents receive request, successful-tool-call, and output-token limits, then log only `result.usage.requests`; the TUI completion event contains history and output, not `result.usage`. The context-map distiller only has a two-request limit and logs its usage. These observations identify existing integration boundaries; this investigation requests no code change.

## Approach

1. Preserve provider-reported `RunUsage` as the authoritative billing and reporting quantity. Do not use character-count estimates for billing or combine cache/audio child fields with their parent totals.
2. Use `UsageLimits` for in-run ceilings. Treat token limits without preflight counting as post-response circuit breakers, while `request_limit` and `tool_calls_limit` stop work before the next model or tool action respectively.
3. Carry the preceding `RunUsage` through `usage=` only when enforcing a cross-turn cumulative budget. Keep the normal per-turn result separate when product reporting needs per-turn cost.
4. If a future change needs an input-context guard on the default Azure route, validate `model.count_tokens()` against the configured deployment before enabling `count_tokens_before_request`; retain post-response limits when the provider cannot count preflight.

## Verification

- Confirm the locked version in `uv.lock` is `pydantic-ai==2.27.0` before relying on these APIs.
- Cross-check the installed source: `pydantic_ai/usage.py:82-201` for the inclusive token buckets and `total_tokens`; `usage.py:303-334` for provider extraction; `usage.py:371-414` for run aggregation; `usage.py:417-573` for limits and check methods; `_agent_graph.py:1583-1601` (preflight) and `1758-1775` (post-response increment and checks).
- Cross-check Pydantic's API references: <https://pydantic.dev/docs/ai/api/pydantic-ai/usage/> and <https://pydantic.dev/docs/ai/api/pydantic-ai/run/>.
- If adding any configuration later, exercise one agent run with a `FunctionModel` that reports known input/output values, then verify `result.usage.total_tokens` equals their sum and `UsageLimitExceeded` occurs at the documented boundary.

## Assumptions & contingencies

This report concerns Pydantic AI 2.27.0, the locked dependency observed in this workspace. If execution upgrades that package, re-read the installed `usage.py` and the current API reference before treating field names or limit timing as stable.

## Critical files & anchors

- `pyproject.toml`, dependency declaration: constrains the investigation to Pydantic AI 2.27.0.
- `.venv/lib/python3.14/site-packages/pydantic_ai/usage.py`, `RequestUsage`, `RunUsage`, `UsageLimits`: installed accounting and enforcement semantics.
- `.venv/lib/python3.14/site-packages/pydantic_ai/_agent_graph.py`, `_prepare_request` and `_append_response`: execution order for preflight and post-response checks.
- `src/corvid_harness/config.py`, `usage_limits`: primary-run configuration currently passed to Pydantic AI.
- `src/corvid_harness/skills/delegation.py`, `run_delegated_agent`: child-agent output budget configuration.
