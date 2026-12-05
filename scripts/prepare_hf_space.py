"""Stage a clean, self-contained Hugging Face Docker Space directory for backend deployment."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_DEPLOY_DIR = REPO_ROOT / "deploy" / "huggingface"

REQUIRED_MODEL_FILES = (
    "models/building_detector/best.pt",
    "models/damage_classifier/best.pt",
    "models/damage_classifier/class_names.json",
    "models/survivor_detector/best.pt",
    "models/survivor_detector/config.json",
)

IGNORE_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "tests"}


def _ignore_copy(_dir: str, names: list[str]) -> set[str]:
    return {
        n
        for n in names
        if n in IGNORE_NAMES or n.endswith(".pyc") or n.endswith(".egg-info")
    }


def _verify_models(repo_root: Path, allow_smoke: bool = False) -> None:
    missing = [rel for rel in REQUIRED_MODEL_FILES if not (repo_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing trained model artifacts required for backend deployment: {missing}"
        )

    if not allow_smoke:
        for model_name in ("building_detector", "damage_classifier", "survivor_detector"):
            metrics_path = repo_root / "models" / model_name / "metrics.json"
            if metrics_path.is_file():
                data = json.loads(metrics_path.read_text(encoding="utf-8"))
                if data.get("smoke_test") is True:
                    raise ValueError(
                        f"Refusing to stage {model_name}: smoke_test=True in {metrics_path}. "
                        "Pass --allow-smoke only for rehearsal containers."
                    )


def stage_hf_space(dest: Path, *, repo_root: Path = REPO_ROOT, allow_smoke: bool = False) -> dict[str, object]:
    """Populate `dest` with HF Space Dockerfile, starter script, services, shared, and weights.

    Preserves an existing `dest/.git` directory so users can clone their HF Space first,
    run this script targeting the cloned directory, and `git push`.
    """
    _verify_models(repo_root, allow_smoke=allow_smoke)
    hf_dir = repo_root / "deploy" / "huggingface"
    dest.mkdir(parents=True, exist_ok=True)

    # Remove old staged contents while keeping `.git` intact if cloning into `dest`.
    for child in list(dest.iterdir()):
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    for root_file in ("Dockerfile", "README.md", ".gitattributes"):
        shutil.copy2(hf_dir / root_file, dest / root_file)

    # Write shell entrypoint with strict LF line endings so Linux containers never fail on CRLF.
    start_sh_text = (hf_dir / "start_hf.sh").read_text(encoding="utf-8").replace("\r\n", "\n")
    (dest / "start_hf.sh").write_bytes(start_sh_text.encode("utf-8"))

    shutil.copytree(repo_root / "shared", dest / "shared", ignore=_ignore_copy)

    for svc in ("damage_service", "survivor_service", "gateway"):
        src_svc = repo_root / "services" / svc
        dst_svc = dest / "services" / svc
        dst_svc.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_svc / "requirements.txt", dst_svc / "requirements.txt")
        shutil.copytree(src_svc / "app", dst_svc / "app", ignore=_ignore_copy)

    shutil.copytree(repo_root / "models", dest / "models", ignore=_ignore_copy)

    files = [p for p in dest.rglob("*") if p.is_file() and ".git" not in p.parts]
    total_mb = round(sum(p.stat().st_size for p in files) / (1024 * 1024), 2)
    return {
        "dest": str(dest),
        "file_count": len(files),
        "total_mb": total_mb,
    }


def main() -> int:
    default_dest = REPO_ROOT.parent / "hf_disaster_ai_backend"
    parser = argparse.ArgumentParser(description="Prepare Hugging Face Docker Space directory.")
    parser.add_argument("--dest", type=Path, default=default_dest)
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()

    summary = stage_hf_space(args.dest, allow_smoke=args.allow_smoke)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
