"""Orchestrator for optional Groq Situation Briefing with validation and SHA-256 caching."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from app.briefing.groq_client import GroqClient
from app.briefing.template_briefing import build_briefing_payload, render_template_briefing
from app.briefing.validator import validate_briefing_text
from disaster_shared import BriefingHealthInfo, BriefingResponse

logger = logging.getLogger("gateway.briefing")


class BriefingService:
    """Generates, validates, and caches rescue situation briefings."""

    def __init__(
        self,
        enabled: bool = False,
        api_key: str = "",
        model: str = "",
        timeout_s: float = 5.0,
        default_send_location: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.default_send_location = bool(default_send_location)
        self.client = GroqClient(api_key=api_key, model=model, timeout_s=timeout_s)
        self._cache: dict[str, BriefingResponse] = {}
        self.last_status: str | None = None

    def health_info(self) -> BriefingHealthInfo:
        return BriefingHealthInfo(
            enabled=self.enabled,
            key_present=self.client.key_present,
            last_status=self.last_status,
        )

    @staticmethod
    def _cache_key(payload: dict[str, Any], model: str, enabled: bool) -> str:
        canonical = json.dumps(
            {"payload": payload, "model": model, "enabled": enabled},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    async def get_briefing(
        self,
        result_id: str,
        analysis_json: dict[str, Any],
        http_client: httpx.AsyncClient,
        include_location: bool | None = None,
    ) -> BriefingResponse:
        send_loc = self.default_send_location if include_location is None else bool(include_location)
        payload = build_briefing_payload(analysis_json, send_location=send_loc)
        cache_key = self._cache_key(payload, self.client.model, self.enabled)

        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(update={"id": result_id})

        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        template_text = render_template_briefing(payload)

        if not self.enabled:
            resp = BriefingResponse(
                id=result_id,
                text=template_text,
                source="template",
                model=None,
                fallback_reason="disabled",
                validated=True,
                generated_at=now_iso,
            )
            self.last_status = "template:disabled"
            self._cache[cache_key] = resp
            return resp

        if not self.client.key_present:
            resp = BriefingResponse(
                id=result_id,
                text=template_text,
                source="template",
                model=None,
                fallback_reason="no_key",
                validated=True,
                generated_at=now_iso,
            )
            self.last_status = "template:no_key"
            self._cache[cache_key] = resp
            return resp

        groq_res = await self.client.generate_briefing(http_client, payload)
        if groq_res.text is None:
            reason = groq_res.fallback_reason or "network_error"
            resp = BriefingResponse(
                id=result_id,
                text=template_text,
                source="template",
                model=groq_res.model,
                fallback_reason=reason,
                validated=True,
                generated_at=now_iso,
            )
            self.last_status = f"template:{reason}"
            self._cache[cache_key] = resp
            return resp

        is_valid, fail_detail = validate_briefing_text(groq_res.text, payload)
        if not is_valid:
            logger.warning(
                "Groq briefing rejected by validator (%s); falling back to template.",
                fail_detail,
            )
            resp = BriefingResponse(
                id=result_id,
                text=template_text,
                source="template",
                model=groq_res.model,
                fallback_reason="validation_failed",
                validated=True,
                generated_at=now_iso,
            )
            self.last_status = "template:validation_failed"
            self._cache[cache_key] = resp
            return resp

        resp = BriefingResponse(
            id=result_id,
            text=groq_res.text.strip(),
            source="groq",
            model=groq_res.model,
            fallback_reason=None,
            validated=True,
            generated_at=now_iso,
        )
        self.last_status = "groq:ok"
        self._cache[cache_key] = resp
        return resp
