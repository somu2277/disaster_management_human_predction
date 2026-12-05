"""Shared training utilities: seeding, subset dataset builder for smoke tests, metrics & plots."""

from __future__ import annotations

import json
import os
import random
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> str:
    """Resolve training device ('0' for CUDA GPU, 'cpu' otherwise)."""
    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def build_yolo_smoke_subset(
    source_data_yaml: Path,
    subset_dir: Path,
    max_samples: int = 50,
    seed: int = 42,
) -> Path:
    """Create a tiny <= max_samples YOLO dataset copy for CPU smoke tests."""
    meta = yaml.safe_load(source_data_yaml.read_text(encoding="utf-8"))
    src_root = Path(meta["path"])
    if subset_dir.exists():
        shutil.rmtree(subset_dir)

    rng = random.Random(seed)
    for split_key in ("train", "val"):
        rel_img = meta.get(split_key)
        if not rel_img:
            continue
        in_img_dir = src_root / rel_img
        in_lbl_dir = src_root / rel_img.replace("images", "labels", 1)

        out_img_dir = subset_dir / rel_img
        out_lbl_dir = subset_dir / rel_img.replace("images", "labels", 1)
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        imgs = sorted(p for p in in_img_dir.iterdir() if p.is_file())
        # Prefer images that actually contain annotations so YOLO val computes non-empty metrics
        non_empty = [
            p
            for p in imgs
            if (in_lbl_dir / f"{p.stem}.txt").is_file()
            and (in_lbl_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip() != ""
        ]
        pool = non_empty if len(non_empty) >= min(max_samples, len(imgs)) else imgs
        cap = max_samples if split_key == "train" else min(20, max_samples)
        chosen = rng.sample(pool, min(cap, len(pool))) if len(pool) > cap else pool

        for img_p in chosen:
            shutil.copy2(img_p, out_img_dir / img_p.name)
            lbl_p = in_lbl_dir / f"{img_p.stem}.txt"
            if lbl_p.is_file():
                shutil.copy2(lbl_p, out_lbl_dir / lbl_p.name)
            else:
                (out_lbl_dir / f"{img_p.stem}.txt").write_text("", encoding="utf-8")

    subset_yaml = dict(meta)
    subset_yaml["path"] = subset_dir.as_posix()
    subset_yaml.pop("test", None)
    out_yaml = subset_dir / "data.yaml"
    out_yaml.write_text(yaml.safe_dump(subset_yaml, sort_keys=False), encoding="utf-8")
    return out_yaml


def save_run_metadata(
    out_dir: Path,
    config: dict[str, Any],
    metrics: dict[str, Any],
    is_smoke_test: bool,
) -> None:
    """Save config snapshot, metrics JSON, and SMOKE-TEST marker when applicable."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "saved_at": datetime.now(UTC).isoformat(),
        "smoke_test": is_smoke_test,
        "warning": "SMOKE-TEST WEIGHTS, NOT ACCURATE" if is_smoke_test else None,
        "metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "train_config_used.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    if is_smoke_test:
        (out_dir / "SMOKE_TEST_ONLY.txt").write_text(
            "SMOKE-TEST WEIGHTS, NOT ACCURATE\n"
            "Generated on a CPU-only host using <= 50 samples for 1 epoch per the No-GPU rule.\n"
            "Run the corresponding Google Colab T4 notebook in notebooks/ for full training.\n",
            encoding="utf-8",
        )


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str = "Damage Classification Confusion Matrix",
) -> None:
    """Save confusion matrix heatmap PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def atomic_copy(src: Path, dst: Path) -> None:
    """Copy src to dst using a temp sibling + atomic os.replace (safe for Drive FUSE mounts)."""
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def restore_completed_outputs(
    ckpt_dir: Path | None,
    out_dir: Path,
    report_dir: Path,
    required_files: tuple[str, ...],
    is_smoke: bool,
) -> dict[str, Any] | None:
    """If ckpt_dir already has a COMPLETED.json matching smoke mode, restore artifacts to out_dir."""
    if ckpt_dir is None:
        return None
    marker = ckpt_dir / "COMPLETED.json"
    metrics_ckpt = ckpt_dir / "metrics.json"
    if not marker.is_file() or not metrics_ckpt.is_file():
        return None
    try:
        marker_data = json.loads(marker.read_text(encoding="utf-8"))
        if bool(marker_data.get("smoke_test", False)) != bool(is_smoke):
            return None
        for fname in required_files:
            if not (ckpt_dir / fname).is_file():
                return None
    except Exception:  # noqa: BLE001
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    for fname in (*required_files, "metrics.json", "train_config_used.yaml"):
        src = ckpt_dir / fname
        if src.is_file():
            atomic_copy(src, out_dir / fname)
            if fname in ("metrics.json", "train_config_used.yaml"):
                atomic_copy(src, report_dir / fname)
    loaded = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    print(f"[resume] Already completed in {ckpt_dir}; restored outputs to {out_dir}.", flush=True)
    return dict(loaded.get("metrics", loaded))


def save_completed_outputs(
    ckpt_dir: Path | None,
    out_dir: Path,
    filenames: tuple[str, ...],
    is_smoke: bool,
) -> None:
    """Persist final model files, metrics, and COMPLETED.json atomically to ckpt_dir."""
    if ckpt_dir is None:
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname in (*filenames, "metrics.json", "train_config_used.yaml"):
        src = out_dir / fname
        if src.is_file():
            atomic_copy(src, ckpt_dir / fname)
    marker = ckpt_dir / "COMPLETED.json"
    tmp = ckpt_dir / ".COMPLETED.json.tmp"
    tmp.write_text(
        json.dumps({"completed_at": datetime.now(UTC).isoformat(), "smoke_test": is_smoke}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, marker)


def sync_yolo_stage_to_checkpoint_dir(trainer: Any, ckpt_stage_dir: Path) -> None:
    """Ultralytics epoch-end callback: atomically copy last.pt, best.pt, results.csv to Drive/ckpt dir."""
    save_dir = Path(trainer.save_dir)
    for rel in ("weights/last.pt", "weights/best.pt", "results.csv"):
        src = save_dir / rel
        if src.is_file():
            atomic_copy(src, ckpt_stage_dir / rel)


def mark_yolo_stage_done(ckpt_stage_dir: Path | None, best_src: Path) -> None:
    """Persist finished YOLO stage best weights and STAGE_DONE.json marker."""
    if ckpt_stage_dir is None:
        return
    if best_src.is_file():
        atomic_copy(best_src, ckpt_stage_dir / "weights" / "best.pt")
    tmp = ckpt_stage_dir / ".STAGE_DONE.json.tmp"
    ckpt_stage_dir.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({"done_at": datetime.now(UTC).isoformat()}, indent=2), encoding="utf-8")
    os.replace(tmp, ckpt_stage_dir / "STAGE_DONE.json")


def prepare_yolo_resume(
    local_stage_dir: Path,
    ckpt_stage_dir: Path | None,
) -> tuple[bool, Path | None]:
    """Check stage completion or resumable epoch checkpoint across ckpt_stage_dir and local_stage_dir.

    Returns (is_stage_done, best_or_last_pt_path).
    """
    if ckpt_stage_dir is not None and (ckpt_stage_dir / "STAGE_DONE.json").is_file():
        ckpt_best = ckpt_stage_dir / "weights" / "best.pt"
        if ckpt_best.is_file():
            atomic_copy(ckpt_best, local_stage_dir / "weights" / "best.pt")
            return True, local_stage_dir / "weights" / "best.pt"

    local_last = local_stage_dir / "weights" / "last.pt"
    ckpt_last = (ckpt_stage_dir / "weights" / "last.pt") if ckpt_stage_dir is not None else None
    if ckpt_last is not None and ckpt_last.is_file():
        if not local_last.is_file() or ckpt_last.stat().st_mtime >= local_last.stat().st_mtime:
            for rel in ("weights/last.pt", "weights/best.pt", "results.csv"):
                src = ckpt_stage_dir / rel
                if src.is_file():
                    atomic_copy(src, local_stage_dir / rel)

    if local_last.is_file():
        try:
            ckpt = torch.load(local_last, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and ckpt.get("epoch", -1) != -1 and ckpt.get("optimizer") is not None:
                print(
                    f"[resume] Found unfinished YOLO checkpoint at epoch {int(ckpt['epoch']) + 1}: {local_last}",
                    flush=True,
                )
                return False, local_last
            best_pt = local_stage_dir / "weights" / "best.pt"
            if best_pt.is_file():
                return True, best_pt
        except Exception as exc:  # noqa: BLE001
            print(f"[resume] Ignoring unreadable YOLO last.pt ({exc}); starting fresh.", flush=True)

    return False, None
