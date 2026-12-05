"""Phase 12: End-to-end demo uploading >=10 real test/val images, validating schema, and saving samples."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

from disaster_shared import AnalyzeResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _collect_samples() -> list[tuple[Path, str, float | None, float | None]]:
    """Collect >= 10 images across xBD test, VisDrone val, and SARD val."""
    samples: list[tuple[Path, str, float | None, float | None]] = []

    xbd_test = REPO_ROOT / "data" / "processed" / "xbd_buildings" / "images" / "test"
    if xbd_test.is_dir():
        for idx, p in enumerate(sorted(xbd_test.iterdir())):
            if p.suffix.lower() in IMAGE_EXTS:
                # Optional demo map coordinates only when user passes manual coordinates
                lat = 15.8281 + idx * 0.004
                lon = 78.0373 + idx * 0.004
                samples.append((p, "xbd_test", lat, lon))
            if len([s for s in samples if s[1] == "xbd_test"]) >= 4:
                break

    vis_val = REPO_ROOT / "data" / "processed" / "visdrone_person" / "images" / "val"
    if vis_val.is_dir():
        for idx, p in enumerate(sorted(vis_val.iterdir())):
            if p.suffix.lower() in IMAGE_EXTS:
                samples.append((p, "visdrone_val", 17.3850 + idx * 0.004, 78.4867 + idx * 0.004))
            if len([s for s in samples if s[1] == "visdrone_val"]) >= 4:
                break

    sard_val = REPO_ROOT / "data" / "processed" / "sard_person" / "images" / "val"
    if sard_val.is_dir():
        for p in sorted(sard_val.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                # Leave manual coords empty on last few so "No location" path is also exercised
                samples.append((p, "sard_val", None, None))
            if len([s for s in samples if s[1] == "sard_val"]) >= 4:
                break

    return samples


def run_e2e_demo(gateway_url: str) -> dict[str, object]:
    samples = _collect_samples()
    if len(samples) < 10:
        raise RuntimeError(f"Expected >= 10 sample images, found only {len(samples)}")

    out_samples_dir = REPO_ROOT / "reports" / "samples"
    out_samples_dir.mkdir(parents=True, exist_ok=True)

    results_summary: list[dict[str, object]] = []
    latencies_ms: list[float] = []

    with httpx.Client(base_url=gateway_url, timeout=60.0) as client:
        health_resp = client.get("/api/health")
        health_resp.raise_for_status()
        health_data = health_resp.json()
        print(f"[e2e] Gateway health: {health_data}", flush=True)

        for idx, (img_path, domain, lat, lon) in enumerate(samples, start=1):
            mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
            form_data = {}
            if lat is not None and lon is not None:
                form_data = {"lat": str(lat), "lon": str(lon)}

            t0 = time.perf_counter()
            with img_path.open("rb") as f:
                resp = client.post(
                    "/api/analyze",
                    files={"file": (img_path.name, f, mime)},
                    data=form_data,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()

            payload = resp.json()
            parsed = AnalyzeResponse.model_validate(payload)
            assert parsed.damage.status == "ok", f"Damage failed on {img_path.name}: {payload}"
            assert parsed.survivors.status == "ok", f"Survivors failed on {img_path.name}: {payload}"
            latencies_ms.append(round(elapsed_ms, 2))

            ann_resp = client.get(f"/api/results/{parsed.id}/annotated")
            ann_resp.raise_for_status()
            ann_file = out_samples_dir / f"{idx:02d}_{domain}_{img_path.stem}_annotated.jpg"
            ann_file.write_bytes(ann_resp.content)

            results_summary.append(
                {
                    "id": parsed.id,
                    "domain": domain,
                    "filename": parsed.filename,
                    "gps_source": parsed.gps.source,
                    "building_count": parsed.damage.building_count,
                    "worst_class": parsed.damage.worst_class,
                    "survivor_count": parsed.survivors.count,
                    "priority_score": parsed.priority.score,
                    "priority_level": parsed.priority.level,
                    "e2e_latency_ms": round(elapsed_ms, 2),
                    "annotated_path": ann_file.relative_to(REPO_ROOT).as_posix(),
                }
            )
            print(
                f"[e2e] {idx:02d}/{len(samples)} {domain} {img_path.name}: "
                f"bldgs={parsed.damage.building_count}, surv={parsed.survivors.count}, "
                f"priority={parsed.priority.score}({parsed.priority.level}), {elapsed_ms:.1f} ms",
                flush=True,
            )

    sorted_lat = sorted(latencies_ms)
    p95_idx = max(0, int(round(0.95 * (len(sorted_lat) - 1))))
    report = {
        "gateway_url": gateway_url,
        "health_snapshot": health_data,
        "total_images": len(results_summary),
        "median_latency_ms": round(statistics.median(latencies_ms), 2),
        "p95_latency_ms": round(sorted_lat[p95_idx], 2),
        "samples": results_summary,
    }
    report_path = REPO_ROOT / "reports" / "e2e_latency.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[e2e] Saved {report_path.relative_to(REPO_ROOT).as_posix()}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E2E verification against running gateway.")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    run_e2e_demo(args.gateway_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
