"""Structured non-image payload builder and deterministic template briefing generator."""

from __future__ import annotations

from typing import Any


def build_briefing_payload(
    analysis_json: dict[str, Any],
    send_location: bool = False,
) -> dict[str, Any]:
    """Extract ONLY structured, non-image telemetry for briefing generation.

    Never includes images, filenames, file paths, or raw detection arrays.
    Location is included ONLY when send_location=True and valid lat/lon exist,
    rounded to 3 decimal places (~110 m).
    """
    damage = analysis_json.get("damage") or {}
    counts = damage.get("counts") or {}
    survivors = analysis_json.get("survivors") or {}
    priority = analysis_json.get("priority") or {}
    gps = analysis_json.get("gps") or {}

    payload: dict[str, Any] = {
        "damage_status": damage.get("status", "unavailable"),
        "building_count": int(damage.get("building_count") or 0),
        "damage_counts": {
            "no_damage": int(counts.get("no_damage") or 0),
            "minor_damage": int(counts.get("minor_damage") or 0),
            "major_damage": int(counts.get("major_damage") or 0),
            "destroyed": int(counts.get("destroyed") or 0),
        },
        "worst_class": damage.get("worst_class"),
        "survivor_status": survivors.get("status", "unavailable"),
        "survivor_count": int(survivors.get("count") or 0),
        "priority_score": int(priority.get("score") or 0),
        "priority_level": str(priority.get("level") or "LOW"),
        "created_at": str(analysis_json.get("created_at") or ""),
        "warning": analysis_json.get("warning"),
    }

    if (
        send_location
        and gps.get("source") != "none"
        and isinstance(gps.get("lat"), (int, float))
        and isinstance(gps.get("lon"), (int, float))
    ):
        payload["approximate_location"] = {
            "lat": round(float(gps["lat"]), 3),
            "lon": round(float(gps["lon"]), 3),
        }

    return payload


def render_template_briefing(payload: dict[str, Any]) -> str:
    """Render a deterministic, hallucination-free situation briefing from structured counts."""
    counts = payload["damage_counts"]
    n_destroyed = counts["destroyed"]
    n_major = counts["major_damage"]
    n_minor = counts["minor_damage"]
    n_no = counts["no_damage"]
    survivors = payload["survivor_count"]
    score = payload["priority_score"]
    level = payload["priority_level"]

    if payload.get("damage_status") == "unavailable":
        damage_sentence = "Building damage assessment is currently unavailable."
    else:
        damage_sentence = (
            f"{n_destroyed} destroyed, {n_major} major-damage, {n_minor} minor-damage, "
            f"and {n_no} undamaged buildings observed."
        )

    if payload.get("survivor_status") == "unavailable":
        survivor_sentence = "Survivor detection is currently unavailable."
    else:
        noun = "survivor" if survivors == 1 else "survivors"
        survivor_sentence = f"{survivors} possible {noun} detected."

    parts = [
        f"{damage_sentence} {survivor_sentence}",
        f"Priority {score}/10 ({level}).",
    ]

    loc = payload.get("approximate_location")
    if isinstance(loc, dict) and "lat" in loc and "lon" in loc:
        parts.append(f"Approximate coordinates: {loc['lat']}, {loc['lon']}.")

    warning = payload.get("warning")
    if warning:
        parts.append(f"Warning: {warning}")

    return " ".join(parts)
