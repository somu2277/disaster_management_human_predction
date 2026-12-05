"""Async httpx client for Groq's OpenAI-compatible chat completions & models endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from disaster_shared import BriefingFallbackReason

logger = logging.getLogger("gateway.briefing")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

SYSTEM_PROMPT = (
    "You write concise disaster-response situation briefings for rescue teams from structured telemetry JSON. "
    "Use ONLY facts and numbers explicitly present in the JSON. "
    "Report only counts, damage severity classes, priority score/level, warnings, and provided coordinates. "
    "Never invent numbers, locations, place names, causes, or advice, and never describe survivor health or condition (such as stable, safe, or injured). "
    "Make NO medical or legal claims. "
    "Write at most 4 short sentences in plain English. "
    "If expressing priority out of 10, write it strictly as '<score>/10'."
)


@dataclass
class GroqCallResult:
    text: str | None
    model: str | None
    fallback_reason: BriefingFallbackReason | None
    rate_limit_remaining_requests: str | None = None
    rate_limit_remaining_tokens: str | None = None


def _parse_retry_delay(resp: httpx.Response, default_s: float = 0.5) -> float:
    retry_after = resp.headers.get("retry-after")
    if retry_after:
        try:
            return min(2.0, max(0.1, float(retry_after)))
        except ValueError:
            pass
    return default_s


class GroqClient:
    """Thin async httpx client for Groq API with strict secret hygiene."""

    def __init__(self, api_key: str, model: str, timeout_s: float = 5.0) -> None:
        self.api_key = (api_key or "").strip()
        self.model = (model or "").strip()
        self.timeout_s = max(0.5, float(timeout_s))

    @property
    def key_present(self) -> bool:
        return bool(self.api_key)

    async def list_models(self, client: httpx.AsyncClient) -> list[str]:
        """List available Groq model IDs without ever logging credentials."""
        if not self.key_present:
            return []
        resp = await client.get(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return sorted(str(item["id"]) for item in data if "id" in item)

    async def generate_briefing(
        self,
        client: httpx.AsyncClient,
        structured_payload: dict[str, Any],
    ) -> GroqCallResult:
        """Call Groq /chat/completions with 1 retry on network/429/5xx, zero retry on 401/403."""
        if not self.key_present:
            logger.info("Groq briefing skipped (key present: no)")
            return GroqCallResult(text=None, model=None, fallback_reason="no_key")

        if not self.model:
            logger.info("Groq briefing skipped (key present: yes, model not configured)")
            return GroqCallResult(text=None, model=None, fallback_reason="disabled")

        max_tok = 150
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(structured_payload, sort_keys=True)},
            ],
            "temperature": 0.2,
            "max_completion_tokens": max_tok,
            "stream": False,
        }
        lower_model = self.model.lower()
        if "gpt-oss" in lower_model:
            body["reasoning_effort"] = "low"
            body["max_completion_tokens"] = 256
        elif "qwen" in lower_model:
            body["reasoning_effort"] = "none"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_reason: BriefingFallbackReason = "network_error"
        for attempt in range(2):  # initial attempt + 1 retry on transient errors
            try:
                resp = await client.post(
                    GROQ_CHAT_URL,
                    json=body,
                    headers=headers,
                    timeout=self.timeout_s,
                )
                rem_req = resp.headers.get("x-ratelimit-remaining-requests")
                rem_tok = resp.headers.get("x-ratelimit-remaining-tokens")

                if resp.status_code in (401, 403):
                    logger.warning(
                        "Groq authentication failed (HTTP %d, invalid key; key present: yes)",
                        resp.status_code,
                    )
                    return GroqCallResult(
                        text=None,
                        model=self.model,
                        fallback_reason="auth_error",
                        rate_limit_remaining_requests=rem_req,
                        rate_limit_remaining_tokens=rem_tok,
                    )

                if resp.status_code == 429:
                    last_reason = "rate_limited"
                    if attempt == 0:
                        delay = _parse_retry_delay(resp, 0.5)
                        logger.warning("Groq rate limited (429), retrying once after %.2fs", delay)
                        await asyncio.sleep(delay)
                        continue
                    return GroqCallResult(
                        text=None,
                        model=self.model,
                        fallback_reason="rate_limited",
                        rate_limit_remaining_requests=rem_req,
                        rate_limit_remaining_tokens=rem_tok,
                    )

                if resp.status_code >= 500:
                    last_reason = "network_error"
                    if attempt == 0:
                        logger.warning("Groq server error HTTP %d, retrying once", resp.status_code)
                        await asyncio.sleep(0.3)
                        continue
                    return GroqCallResult(
                        text=None,
                        model=self.model,
                        fallback_reason="network_error",
                    )

                if resp.status_code >= 400:
                    logger.warning("Groq client error HTTP %d", resp.status_code)
                    return GroqCallResult(
                        text=None,
                        model=self.model,
                        fallback_reason="network_error",
                    )

                payload = resp.json()
                choices = payload.get("choices") or []
                content = ""
                if choices:
                    content = str((choices[0].get("message") or {}).get("content") or "").strip()

                if not content:
                    return GroqCallResult(
                        text=None,
                        model=self.model,
                        fallback_reason="empty_response",
                        rate_limit_remaining_requests=rem_req,
                        rate_limit_remaining_tokens=rem_tok,
                    )

                return GroqCallResult(
                    text=content,
                    model=self.model,
                    fallback_reason=None,
                    rate_limit_remaining_requests=rem_req,
                    rate_limit_remaining_tokens=rem_tok,
                )

            except httpx.TimeoutException:
                last_reason = "timeout"
                if attempt == 0:
                    logger.warning("Groq request timed out (%.1fs), retrying once", self.timeout_s)
                    await asyncio.sleep(0.2)
                    continue
            except httpx.RequestError as exc:
                last_reason = "network_error"
                if attempt == 0:
                    logger.warning("Groq network error (%s), retrying once", type(exc).__name__)
                    await asyncio.sleep(0.2)
                    continue

        return GroqCallResult(text=None, model=self.model, fallback_reason=last_reason)
