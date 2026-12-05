"""Deterministic priority scoring for disaster response triage."""

from __future__ import annotations

from disaster_shared import (
    SEVERITY_POINTS,
    DamageGatewaySection,
    PriorityInfo,
    PriorityLevel,
    SurvivorGatewaySection,
)

CLASS_LABELS = {
    "no_damage": "No damage",
    "minor_damage": "Minor damage",
    "major_damage": "Major damage",
    "destroyed": "Destroyed",
}


def compute_priority(
    damage: DamageGatewaySection,
    survivors: SurvivorGatewaySection,
) -> PriorityInfo:
    """Compute deterministic 0..10 priority score and human-readable explanation.

    Formula:
      severity_points = {no_damage: 0, minor_damage: 2, major_damage: 5, destroyed: 7}
      priority = min(10, max(severity_points over buildings) + min(3, survivor_count))
      levels: 0-2 LOW, 3-5 MEDIUM, 6-8 HIGH, 9-10 CRITICAL
    """
    max_damage_pts = 0
    worst_cls: str | None = None

    if damage.status == "ok" and damage.buildings:
        for b in damage.buildings:
            pts = SEVERITY_POINTS[b.damage_class]
            if pts >= max_damage_pts:
                max_damage_pts = pts
                worst_cls = b.damage_class

    survivor_count = (
        int(survivors.count or 0) if survivors.status == "ok" else 0
    )
    survivor_pts = min(3, max(0, survivor_count))
    score = min(10, max_damage_pts + survivor_pts)

    if score <= 2:
        level: PriorityLevel = "LOW"
    elif score <= 5:
        level = "MEDIUM"
    elif score <= 8:
        level = "HIGH"
    else:
        level = "CRITICAL"

    if damage.status != "ok":
        dmg_part = "Damage service unavailable (0)"
    elif worst_cls is None:
        dmg_part = "No buildings detected (0)"
    else:
        dmg_part = f"{CLASS_LABELS[worst_cls]} buildings present ({max_damage_pts})"

    if survivors.status != "ok":
        surv_part = "survivor service unavailable (+0)"
    elif survivor_count == 0:
        surv_part = "0 survivors detected (+0)"
    elif survivor_count > 3:
        surv_part = f"{survivor_count} survivors detected (+3, capped at +3)"
    else:
        noun = "survivor" if survivor_count == 1 else "survivors"
        surv_part = f"{survivor_count} {noun} detected (+{survivor_pts})"

    return PriorityInfo(score=score, level=level, explanation=f"{dmg_part} + {surv_part}")
