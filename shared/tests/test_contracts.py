from disaster_shared import (
    DAMAGE_CLASSES,
    SEVERITY_POINTS,
    AnalyzeResponse,
    DamageCounts,
    DamageGatewaySection,
    GpsInfo,
    PriorityInfo,
    SurvivorGatewaySection,
    TimingsMs,
)


def test_damage_classes_fixed_order() -> None:
    assert DAMAGE_CLASSES == ("no_damage", "minor_damage", "major_damage", "destroyed")
    assert set(SEVERITY_POINTS.keys()) == set(DAMAGE_CLASSES)


def test_analyze_response_roundtrip() -> None:
    resp = AnalyzeResponse(
        id="00000000-0000-0000-0000-000000000001",
        filename="scene_001.jpg",
        created_at="2026-12-04T10:25:00Z",
        gps=GpsInfo(lat=15.8281, lon=78.0373, source="exif"),
        damage=DamageGatewaySection(
            status="ok",
            building_count=1,
            counts=DamageCounts(major_damage=1),
            worst_class="major_damage",
            buildings=[],
        ),
        survivors=SurvivorGatewaySection(status="ok", count=2, detections=[]),
        priority=PriorityInfo(
            score=7,
            level="HIGH",
            explanation="Major damage buildings present (5) + 2 survivors detected (+2)",
        ),
        timings_ms=TimingsMs(damage=100, survivors=80, total=190),
        model_versions={"building_detector": "v1", "damage_classifier": "v1"},
        mock_mode=False,
    )
    dumped = resp.model_dump(exclude_none=True)
    assert dumped["gps"]["source"] == "exif"
    assert dumped["priority"]["level"] == "HIGH"
