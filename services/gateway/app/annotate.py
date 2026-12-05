"""Render annotated aerial images with building damage boxes and survivor boxes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from disaster_shared import DamageGatewaySection, SurvivorGatewaySection

# BGR colors for OpenCV drawing
DAMAGE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "no_damage": (60, 180, 75),      # green
    "minor_damage": (0, 215, 255),   # yellow
    "major_damage": (0, 130, 255),   # orange
    "destroyed": (48, 48, 235),      # red
}
SURVIVOR_COLOR_BGR: tuple[int, int, int] = (230, 50, 200)  # purple/magenta


def draw_annotations(
    image: Image.Image,
    damage: DamageGatewaySection,
    survivors: SurvivorGatewaySection,
    out_path: Path,
) -> Path:
    """Draw colored building boxes and purple survivor boxes onto image and save to out_path."""
    rgb = np.asarray(image.convert("RGB"))
    canvas = rgb[:, :, ::-1].copy()

    if damage.status == "ok" and damage.buildings:
        for b in damage.buildings:
            x1, y1, x2, y2 = [int(round(v)) for v in b.bbox]
            color = DAMAGE_COLORS_BGR.get(b.damage_class, (200, 200, 200))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{b.damage_class} {b.detector_confidence:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    if survivors.status == "ok" and survivors.detections:
        for s in survivors.detections:
            x1, y1, x2, y2 = [int(round(v)) for v in s.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), SURVIVOR_COLOR_BGR, 2)
            label = f"person {s.confidence:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                SURVIVOR_COLOR_BGR,
                1,
                cv2.LINE_AA,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path
