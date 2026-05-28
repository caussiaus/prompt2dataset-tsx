"""Minimal async LLM client for schema-driven structured output.

Speaks OpenAI-compatible JSON mode against the configured vLLM/SGLang
endpoint. The schema-driven response shape is enforced by emitting a
JSON-shaped system prompt + `response_format={"type":"json_object"}` and
then validating the reply with `orjson.loads`.

This module is the only place the spatial pipeline talks to a model.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import httpx
import orjson
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError

from layout_extract.token_usage import llm_trace_ctx, record_llm_completion
from layout_extract.concurrency import llm_request_slot
from layout_extract.runtime.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _record_usage(resp: Any) -> None:
    trace = llm_trace_ctx.get()
    if trace is None:
        return
    doc_id, field_id, role = trace
    usage = getattr(resp, "usage", None)
    pt = getattr(usage, "prompt_tokens", None) if usage is not None else None
    ct = getattr(usage, "completion_tokens", None) if usage is not None else None
    record_llm_completion(
        doc_id=doc_id,
        field_id=field_id,
        role=role,
        prompt_tokens=pt if isinstance(pt, int) else None,
        completion_tokens=ct if isinstance(ct, int) else None,
    )

_TRUNCATED_EVIDENCE_IDS_RE = re.compile(
    r'("evidence_block_ids"\s*:\s*\[)[^\]]*$',
    re.DOTALL,
)
_TRUNCATED_KEEP_IDS_RE = re.compile(
    r'("keep_block_ids"\s*:\s*\[)[^\]]*$',
    re.DOTALL,
)
# structural-const: max retry temperature to perturb deterministic malformed JSON
_RETRY_TEMPERATURE_MAX: float = 0.3  # structural-const: retry sampling cap
# structural-const: per-attempt temperature increment for decode-retry perturbation
_RETRY_TEMPERATURE_STEP: float = 0.1  # structural-const: retry sampling increment

# llama.cpp / LM Studio return 503 with this body when the server is temporarily
# busy (e.g. recovering from an abruptly killed client). Poll /v1/models instead
# of burning retries against a known-transient server state.
_SERVER_BUSY_PHRASE = "loading model"
_SERVER_BUSY_POLL_INTERVAL = 5.0   # seconds between /v1/models polls
_SERVER_BUSY_POLL_TIMEOUT = 120.0  # give up after this many seconds


async def _wait_for_server(base_url: str, api_key: str) -> None:
    """Poll GET /v1/models until the server returns 200, or timeout."""
    models_url = base_url.rstrip("/").removesuffix("/v1") + "/v1/models"
    deadline = asyncio.get_event_loop().time() + _SERVER_BUSY_POLL_TIMEOUT
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(timeout=10.0) as client:
        while asyncio.get_event_loop().time() < deadline:
            try:
                r = await client.get(models_url, headers=headers)
                if r.status_code == 200:
                    logger.info("LLM server ready (%s)", models_url)
                    return
            except Exception:
                pass
            await asyncio.sleep(_SERVER_BUSY_POLL_INTERVAL)
    logger.warning("LLM server did not become ready within %.0fs — proceeding anyway",
                   _SERVER_BUSY_POLL_TIMEOUT)


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._chat_template_kwargs: dict[str, Any] = {}
        raw_template_kwargs = (self.settings.vllm_chat_template_kwargs_json or "").strip()
        if raw_template_kwargs:
            try:
                parsed_template_kwargs = orjson.loads(raw_template_kwargs)
                if isinstance(parsed_template_kwargs, dict):
                    self._chat_template_kwargs = parsed_template_kwargs
                else:
                    logger.warning(
                        "Ignoring VLLM_CHAT_TEMPLATE_KWARGS: expected JSON object, got %s",
                        type(parsed_template_kwargs).__name__,
                    )
            except Exception as exc:
                logger.warning("Invalid VLLM_CHAT_TEMPLATE_KWARGS JSON: %s", exc)
        self._client = AsyncOpenAI(
            base_url=self.settings.vllm_base_url,
            api_key=self.settings.vllm_api_key,
            timeout=self.settings.vllm_timeout_sec,
            max_retries=0,  # we own retry policy
        )

    async def json_completion(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Issue a JSON-mode completion and return the parsed object.

        When ``json_schema`` is provided the request uses
        ``response_format={"type":"json_schema","json_schema":{...}}`` which
        constrains the model to emit only values that conform to the schema
        (enum values, types, required keys). Falls back to basic json_object
        mode when ``json_schema`` is None so the parameter is fully optional.

        `seed` (or `settings.vllm_seed`) is forwarded to vLLM as OpenAI's
        `seed` field, giving deterministic sampling across T3 runs when the
        server build supports it. Retries on transient errors. Raises if
        the body cannot be parsed as a JSON object after the configured
        retries.
        """
        retries = self.settings.vllm_max_retries
        effective_seed = seed if seed is not None else self.settings.vllm_seed
        base_temperature = (
            temperature if temperature is not None else self.settings.vllm_temperature
        )
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                # On decode retries, perturb sampling slightly and drop fixed seed
                # so we do not deterministically regenerate the same malformed body.
                attempt_temperature = (
                    base_temperature
                    if attempt == 0
                    else min(
                        _RETRY_TEMPERATURE_MAX,
                        max(base_temperature, _RETRY_TEMPERATURE_STEP * attempt),
                    )
                )
                if json_schema is not None:
                    rf: dict[str, Any] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "extraction_response",
                            "schema": json_schema,
                            "strict": True,
                        },
                    }
                else:
                    rf = {"type": "json_object"}
                kwargs: dict[str, Any] = dict(
                    model=self.settings.vllm_model_name,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=attempt_temperature,
                    top_p=top_p if top_p is not None else self.settings.vllm_top_p,
                    max_tokens=max_tokens,
                    response_format=rf,
                )
                if self._chat_template_kwargs:
                    kwargs["extra_body"] = {
                        "chat_template_kwargs": self._chat_template_kwargs,
                    }
                if effective_seed is not None and attempt == 0:
                    kwargs["seed"] = int(effective_seed)
                async with llm_request_slot():
                    resp = await self._client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                content = choice.message.content or ""
                finish_reason = getattr(choice, "finish_reason", None)
                try:
                    parsed = _parse_json_object(content)
                    _record_usage(resp)
                    return parsed
                except ValueError as exc:
                    # Truncation path: if the model hit max_tokens, attempt
                    # a best-effort recovery before burning another full retry.
                    if finish_reason == "length":
                        recovered = _recover_truncated_json_object(content)
                        if recovered is not None:
                            logger.warning(
                                "LLM JSON truncated at max_tokens; recovered partial JSON object"
                            )
                            _record_usage(resp)
                            return recovered
                    raise exc
            except (APIConnectionError, APIStatusError, RateLimitError) as exc:
                last_exc = exc
                # Detect llama.cpp / LM Studio "busy" 503 — poll /v1/models
                # instead of wasting retries with a fixed backoff.
                is_busy_503 = (
                    isinstance(exc, APIStatusError)
                    and exc.response.status_code == 503
                    and _SERVER_BUSY_PHRASE in str(exc).lower()
                )
                if is_busy_503:
                    logger.warning(
                        "LLM server busy (attempt %d/%d) — polling until ready",
                        attempt + 1, retries + 1,
                    )
                    await _wait_for_server(
                        str(self.settings.vllm_base_url),
                        str(self.settings.vllm_api_key or ""),
                    )
                else:
                    wait = min(2 ** attempt, 30)
                    logger.warning("LLM transient error (attempt %d/%d): %s — retrying in %ds",
                                   attempt + 1, retries + 1, exc, wait)
                    await asyncio.sleep(wait)
                continue
            except ValueError as exc:
                last_exc = exc
                logger.warning("LLM JSON decode failed (attempt %d/%d): %s",
                               attempt + 1, retries + 1, exc)
                await asyncio.sleep(min(2 ** attempt, 30))
                continue

        assert last_exc is not None
        raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last_exc}")


def _parse_json_object(content: str) -> dict[str, Any]:
    body = _strip_markdown_fence(content)
    if not body:
        raise ValueError("empty completion body")
    try:
        obj = orjson.loads(body)
    except orjson.JSONDecodeError as exc:
        raise ValueError(f"non-JSON body: {body[:200]!r}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object, got {type(obj).__name__}")
    return obj


def _strip_markdown_fence(content: str) -> str:
    body = content.strip()
    if body.startswith("```"):
        body = body.strip("`")
        if body.lower().startswith("json"):
            body = body[4:].lstrip()
    return body


def _recover_truncated_json_object(content: str) -> dict[str, Any] | None:
    """Best-effort recovery for JSON truncated before closing braces.

    Current high-frequency failure mode is an unterminated `evidence_block_ids`
    array when the model reaches `finish_reason='length'`.
    """
    body = _strip_markdown_fence(content)
    if not body:
        return None

    cleaned = body
    cleaned = _TRUNCATED_EVIDENCE_IDS_RE.sub(r"\1]", cleaned)
    cleaned = _TRUNCATED_KEEP_IDS_RE.sub(r"\1]", cleaned)
    # If the object was cut off mid-stream, close remaining braces.
    open_braces = cleaned.count("{")
    close_braces = cleaned.count("}")
    if open_braces > close_braces:
        cleaned += "}" * (open_braces - close_braces)
    # Remove trailing commas that may appear before auto-closed braces.
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)

    try:
        obj = orjson.loads(cleaned)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None
