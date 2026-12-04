from disaster_shared import DAMAGE_CLASSES


def test_ml_can_import_shared_contracts() -> None:
    assert list(DAMAGE_CLASSES) == [
        "no_damage",
        "minor_damage",
        "major_damage",
        "destroyed",
    ]
