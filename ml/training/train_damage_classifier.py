"""Phase 5: Train ResNet50 4-class building damage severity classifier (damage-service Stage B)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from disaster_shared import DAMAGE_CLASSES
from ml.data.common import REPO_ROOT
from ml.training.common import (
    atomic_copy,
    plot_confusion_matrix,
    restore_completed_outputs,
    save_completed_outputs,
    save_run_metadata,
    seed_everything,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DamageCropDataset(Dataset):
    """Dataset of pre-cropped building patches read from metadata rows."""

    def __init__(self, rows: list[dict[str, str]], class_to_idx: dict[str, int], transform=None) -> None:
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.rows[idx]
        img_path = REPO_ROOT / row["crop_path"]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = transforms.ToTensor()(img)
        label = self.class_to_idx[row["label"]]
        return tensor, label


def _load_split_rows(metadata_csv: Path) -> dict[str, list[dict[str, str]]]:
    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    with metadata_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"]
            if sp in splits and row["label"] in DAMAGE_CLASSES:
                splits[sp].append(row)
    return splits


def _stratified_cap(rows: list[dict[str, str]], max_samples: int, seed: int) -> list[dict[str, str]]:
    """Sample up to max_samples rows while keeping all 4 damage classes represented."""
    if len(rows) <= max_samples:
        return rows
    rng = random.Random(seed)
    by_cls: dict[str, list[dict[str, str]]] = {c: [] for c in DAMAGE_CLASSES}
    for r in rows:
        by_cls[r["label"]].append(r)

    per_cls = max(1, max_samples // len(DAMAGE_CLASSES))
    chosen: list[dict[str, str]] = []
    for cls_name in DAMAGE_CLASSES:
        pool = by_cls[cls_name]
        if pool:
            chosen.extend(rng.sample(pool, min(per_cls, len(pool))))
    if len(chosen) < max_samples:
        chosen_paths = {r["crop_path"] for r in chosen}
        rem = [r for r in rows if r["crop_path"] not in chosen_paths]
        chosen.extend(rng.sample(rem, min(max_samples - len(chosen), len(rem))))
    return chosen[:max_samples]


def _compute_class_weights(rows: list[dict[str, str]], class_names: list[str]) -> torch.Tensor:
    counts = Counter(r["label"] for r in rows)
    total = sum(counts.values())
    weights = []
    for c in class_names:
        cnt = max(1, counts.get(c, 1))
        # Inverse frequency dampened with sqrt to avoid gradient spikes on rare classes
        w = (total / (len(class_names) * cnt)) ** 0.5
        weights.append(min(5.0, float(w)))
    return torch.tensor(weights, dtype=torch.float32)


def _set_trainable_layers(model: nn.Module, unfreeze_prefixes: list[str]) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(prefix) for prefix in unfreeze_prefixes)


def _evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
) -> tuple[dict[str, object], np.ndarray]:
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.tolist())

    labels_idx = list(range(len(class_names)))
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, labels=labels_idx, average="macro", zero_division=0))
    cls_rep = classification_report(
        all_targets,
        all_preds,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_targets, all_preds, labels=labels_idx)

    per_class = {
        cname: {
            "precision": round(float(cls_rep[cname]["precision"]), 4),
            "recall": round(float(cls_rep[cname]["recall"]), 4),
            "f1": round(float(cls_rep[cname]["f1-score"]), 4),
            "support": int(cls_rep[cname]["support"]),
        }
        for cname in class_names
    }

    metrics = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "major_damage_recall": per_class["major_damage"]["recall"],
        "destroyed_recall": per_class["destroyed"]["recall"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    return metrics, cm


def train_damage_classifier(
    config_path: Path,
    force_smoke: bool = False,
    resume: bool = False,
    checkpoint_dir: Path | None = None,
    phase1_epochs_override: int | None = None,
    phase2_epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int | None = None,
) -> dict[str, object]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    has_cuda = torch.cuda.is_available()
    is_smoke = force_smoke or (not has_cuda and bool(cfg.get("smoke_test", {}).get("enabled_on_cpu", True)))
    device = torch.device("cuda" if has_cuda else "cpu")

    class_names = list(cfg.get("class_names", DAMAGE_CLASSES))
    assert tuple(class_names) == DAMAGE_CLASSES, f"Class order mismatch: {class_names}"
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    out_dir = REPO_ROOT / cfg["output_dir"]
    report_dir = REPO_ROOT / cfg["report_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    if resume and checkpoint_dir is not None:
        restored = restore_completed_outputs(
            checkpoint_dir, out_dir, report_dir, ("best.pt", "class_names.json"), is_smoke
        )
        if restored is not None:
            return restored

    splits = _load_split_rows(REPO_ROOT / cfg["metadata_csv"])
    if not splits["train"] or not splits["val"] or not splits["test"]:
        raise RuntimeError(
            f"Empty xBD crop split detected: train={len(splits['train'])}, "
            f"val={len(splits['val'])}, test={len(splits['test'])}"
        )

    if is_smoke:
        smoke_cfg = cfg["smoke_test"]
        max_samples = int(smoke_cfg.get("max_samples", 50))
        splits["train"] = _stratified_cap(splits["train"], max_samples, seed)
        splits["val"] = _stratified_cap(splits["val"], min(24, max_samples), seed + 1)
        splits["test"] = _stratified_cap(splits["test"], min(24, max_samples), seed + 2)
        p1_epochs = int(smoke_cfg.get("phase1_epochs", 1))
        p2_epochs = int(smoke_cfg.get("phase2_epochs", 0))
        batch_size = int(smoke_cfg.get("batch_size", 8))
        num_workers = int(smoke_cfg.get("num_workers", 0))
        print(
            f"[damage_classifier] No CUDA GPU -> CPU smoke test "
            f"(train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})",
            flush=True,
        )
    else:
        p1_epochs = (
            int(phase1_epochs_override)
            if phase1_epochs_override is not None
            else int(cfg["phase1"]["epochs"])
        )
        p2_epochs = (
            int(phase2_epochs_override)
            if phase2_epochs_override is not None
            else int(cfg["phase2"]["epochs"])
        )
        batch_size = (
            int(batch_size_override)
            if batch_size_override is not None
            else int(cfg.get("batch_size", 64))
        )
        num_workers = (
            int(num_workers_override)
            if num_workers_override is not None
            else int(cfg.get("num_workers", 4))
        )

    img_size = int(cfg.get("image_size", 224))
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    loader_kw = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": has_cuda,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(DamageCropDataset(splits["train"], class_to_idx, train_tf), shuffle=True, **loader_kw)
    val_loader = DataLoader(DamageCropDataset(splits["val"], class_to_idx, eval_tf), shuffle=False, **loader_kw)
    test_loader = DataLoader(DamageCropDataset(splits["test"], class_to_idx, eval_tf), shuffle=False, **loader_kw)

    # Load ImageNet pretrained ResNet50 and replace 4-class head
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)

    class_weights = _compute_class_weights(splits["train"], class_names).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(cfg.get("label_smoothing", 0.05)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=has_cuda)

    best_val_f1 = -1.0
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    grad_clip = float(cfg.get("grad_clip_norm", 1.0))
    patience = int(cfg.get("patience", 5))
    weight_decay = float(cfg.get("weight_decay", 0.01))

    phases = [
        ("phase1", p1_epochs, float(cfg["phase1"]["lr"]), list(cfg["phase1"]["unfreeze"])),
        ("phase2", p2_epochs, float(cfg["phase2"]["lr"]), list(cfg["phase2"]["unfreeze"])),
    ]

    history: list[dict[str, object]] = []
    resume_ckpt: dict[str, object] | None = None
    resume_phase_idx = 0
    resume_epoch = 0

    if resume:
        if checkpoint_dir is not None:
            if (checkpoint_dir / "best.pt").is_file() and not best_path.is_file():
                atomic_copy(checkpoint_dir / "best.pt", best_path)
            if (checkpoint_dir / "last.pt").is_file() and (
                not last_path.is_file()
                or (checkpoint_dir / "last.pt").stat().st_mtime >= last_path.stat().st_mtime
            ):
                atomic_copy(checkpoint_dir / "last.pt", last_path)

        if last_path.is_file():
            loaded_last = torch.load(last_path, map_location=device, weights_only=False)
            if bool(loaded_last.get("smoke_test", False)) == is_smoke:
                resume_ckpt = loaded_last
                model.load_state_dict(loaded_last["model_state_dict"])
                best_val_f1 = float(loaded_last.get("best_val_f1", -1.0))
                history = list(loaded_last.get("history", []))
                resume_phase_idx = int(loaded_last.get("phase_idx", 0))
                resume_epoch = int(loaded_last.get("epoch", 0))
                print(
                    f"[damage_classifier] Resuming from {last_path} "
                    f"(phase_idx={resume_phase_idx}, completed_epoch={resume_epoch}, best_val_f1={best_val_f1:.4f})",
                    flush=True,
                )

    for phase_idx, (phase_name, n_epochs, lr, unfreeze_layers) in enumerate(phases):
        if n_epochs <= 0:
            continue
        if resume_ckpt is not None and phase_idx < resume_phase_idx:
            continue
        _set_trainable_layers(model, unfreeze_layers)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs))
        stale_epochs = 0
        start_epoch = 1

        if resume_ckpt is not None and phase_idx == resume_phase_idx:
            start_epoch = resume_epoch + 1
            stale_epochs = int(resume_ckpt.get("stale_epochs", 0))
            if start_epoch <= n_epochs:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
                if has_cuda and "scaler_state_dict" in resume_ckpt:
                    scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            resume_ckpt = None

        for epoch in range(start_epoch, n_epochs + 1):
            model.train()
            running_loss = 0.0
            for images, targets in train_loader:
                images = images.to(device, non_blocking=has_cuda)
                targets = targets.to(device, non_blocking=has_cuda)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=has_cuda):
                    logits = model(images)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * images.size(0)

            scheduler.step()
            train_loss = running_loss / max(1, len(splits["train"]))
            val_metrics, _ = _evaluate_model(model, val_loader, device, class_names)
            val_f1 = float(val_metrics["macro_f1"])
            history.append(
                {
                    "phase": phase_name,
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "val_macro_f1": val_f1,
                    "val_accuracy": val_metrics["accuracy"],
                }
            )
            print(
                f"[damage_classifier] {phase_name} epoch {epoch}/{n_epochs}: "
                f"loss={train_loss:.4f} val_macro_f1={val_f1:.4f} val_acc={val_metrics['accuracy']:.4f}",
                flush=True,
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                stale_epochs = 0
                tmp_best = out_dir / ".best.pt.tmp"
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "class_names": class_names,
                        "arch": "resnet50",
                        "image_size": img_size,
                        "val_macro_f1": best_val_f1,
                        "smoke_test": is_smoke,
                        "training_date": datetime.now(UTC).isoformat(),
                    },
                    tmp_best,
                )
                os.replace(tmp_best, best_path)
                if checkpoint_dir is not None:
                    atomic_copy(best_path, checkpoint_dir / "best.pt")
            else:
                stale_epochs += 1

            # Save resumable epoch checkpoint every epoch (locally and to Drive if configured)
            tmp_last = out_dir / ".last.pt.tmp"
            torch.save(
                {
                    "phase_idx": phase_idx,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_f1": best_val_f1,
                    "stale_epochs": stale_epochs,
                    "history": history,
                    "class_names": class_names,
                    "arch": "resnet50",
                    "image_size": img_size,
                    "smoke_test": is_smoke,
                },
                tmp_last,
            )
            os.replace(tmp_last, last_path)
            if checkpoint_dir is not None:
                atomic_copy(last_path, checkpoint_dir / "last.pt")
                atomic_copy(out_dir / "class_names.json", checkpoint_dir / "class_names.json")

            if stale_epochs >= patience:
                print(f"[damage_classifier] Early stopping triggered in {phase_name}", flush=True)
                break

    if not best_path.is_file():
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "arch": "resnet50",
                "image_size": img_size,
                "val_macro_f1": best_val_f1,
                "smoke_test": is_smoke,
                "training_date": datetime.now(UTC).isoformat(),
            },
            best_path,
        )

    # Load best checkpoint (selected by val macro-F1) and evaluate on untouched test split
    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics, test_cm = _evaluate_model(model, test_loader, device, class_names)

    plot_confusion_matrix(
        test_cm,
        class_names,
        report_dir / "confusion_matrix.png",
        title="xBD Damage Classifier Confusion Matrix" + (" (Smoke Test)" if is_smoke else ""),
    )
    (report_dir / "confusion_matrix.json").write_text(
        json.dumps({"class_names": class_names, "matrix": test_cm.tolist()}, indent=2),
        encoding="utf-8",
    )

    metrics = {
        "best_val_macro_f1": round(best_val_f1, 4),
        "test": test_metrics,
        "history": history,
        "train_samples_used": len(splits["train"]),
        "val_samples_used": len(splits["val"]),
        "test_samples_used": len(splits["test"]),
        "phase1_epochs": p1_epochs,
        "phase2_epochs": p2_epochs,
        "image_size": img_size,
        "status": "NOT TESTED (CPU smoke test only)" if is_smoke else "PASSED",
    }
    save_run_metadata(out_dir, cfg, metrics, is_smoke_test=is_smoke)
    save_run_metadata(report_dir, cfg, metrics, is_smoke_test=is_smoke)
    save_completed_outputs(checkpoint_dir, out_dir, ("best.pt", "class_names.json"), is_smoke)
    print(f"[damage_classifier] Complete. Test metrics: {test_metrics}", flush=True)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ResNet50 damage classifier.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "ml" / "training" / "configs" / "damage_classifier.yaml",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Force <=50-sample CPU smoke test")
    parser.add_argument("--resume", action="store_true", help="Resume from last epoch or completed checkpoint")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory for persistent per-epoch sync (e.g. Drive)")
    parser.add_argument("--phase1-epochs", type=int, default=None)
    parser.add_argument("--phase2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    train_damage_classifier(
        args.config,
        force_smoke=args.smoke_test,
        resume=args.resume,
        checkpoint_dir=args.checkpoint_dir,
        phase1_epochs_override=args.phase1_epochs,
        phase2_epochs_override=args.phase2_epochs,
        batch_size_override=args.batch_size,
        num_workers_override=args.num_workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
