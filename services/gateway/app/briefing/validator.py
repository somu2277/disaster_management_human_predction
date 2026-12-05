"""Programmatic validation for LLM-generated situation briefings."""

from __future__ import annotations

import re
from typing import Any

NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?]+(?:\s+|$)")
DISALLOWED_CLAIM_PATTERN = re.compile(
    r"\b(stable|unstable|injured|uninjured|wounded|deceased|dead|fatal|fatality|fatalities|"
    r"casualty|casualties|hospital|medical|liable|liability|negligence|illegal)\b",
    re.IGNORECASE,
)


def _allowed_numbers(payload: dict[str, Any]) -> set[float]:
    allowed: set[float] = set()
    allowed.add(float(payload.get("building_count", 0)))
    allowed.add(float(payload.get("survivor_count", 0)))
    allowed.add(float(payload.get("priority_score", 0)))
    for val in (payload.get("damage_counts") or {}).values():
        allowed.add(float(val))
    loc = payload.get("approximate_location")
    if isinstance(loc, dict):
        if isinstance(loc.get("lat"), (int, float)):
            allowed.add(round(float(loc["lat"]), 3))
        if isinstance(loc.get("lon"), (int, float)):
            allowed.add(round(float(loc["lon"]), 3))
    return allowed


def validate_briefing_text(text: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate that generated briefing is non-empty, <= 4 sentences, and contains no invented numbers."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False, "empty_response"

    sentences = [s.strip() for s in SENTENCE_SPLIT_PATTERN.split(cleaned) if s.strip()]
    if len(sentences) > 4:
        return False, "exceeds_max_4_sentences"

    # Strip exact "{score}/10" scale notation and exact ISO date literal before scanning raw numbers
    sanitized = cleaned
    score = int(payload.get("priority_score", 0))
    sanitized = re.sub(rf"\b{score}\s*/\s*10\b", f"{score}", sanitized)

    created_at = str(payload.get("created_at") or "")
    if len(created_at) >= 10:
        date_prefix = created_at[:10]
        sanitized = sanitized.replace(date_prefix, " ")
        # Also allow exact UTC timestamp token if repeated verbatim
        sanitized = sanitized.replace(created_at, " ")

    allowed = _allowed_numbers(payload)
    found_tokens = NUMBER_PATTERN.findall(sanitized)

    for tok in found_tokens:
        try:
            num = float(tok)
        except ValueError:
            continue
        if not any(abs(num - ref) <= 1e-6 for ref in allowed):
            return False, f"unexpected_number:{tok}"

    warning_text = str(payload.get("warning") or "").lower()
    for match in DISALLOWED_CLAIM_PATTERN.finditer(cleaned):
        word = match.group(1).lower()
        if word not in warning_text:
            return False, f"disallowed_claim:{word}"

    return True, None
