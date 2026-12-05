"""Create a lightweight project zip for Google Colab excluding data/, models/, venvs, and secrets."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_DIRS_ANYWHERE = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".cache",
    ".ruff_cache",
    ".pytest_cache",
    "__pycache__",
    "dist",
}

EXCLUDED_TOP_LEVEL_DIRS = {
    "data",
    "models",
    "runs",
    "logs",
    "reports",
}

EXCLUDED_SUFFIXES = {".pt", ".pth", ".db", ".sqlite", ".sqlite3", ".zip", ".log"}


def create_colab_zip(output_zip: Path) -> dict[str, object]:
    """Package repo files needed for Colab training into output_zip without heavy/secret files."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(".zip.tmp")

    file_count = 0
    excluded_seen: set[str] = set()

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root_str, dirnames, filenames in os.walk(REPO_ROOT):
            root_path = Path(root_str)
            is_repo_root = root_path.resolve() == REPO_ROOT.resolve()
            kept_dirs = []
            for d in sorted(dirnames):
                if d in EXCLUDED_DIRS_ANYWHERE or (is_repo_root and d in EXCLUDED_TOP_LEVEL_DIRS):
                    excluded_seen.add(d)
                else:
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if fname == ".env" or (fname.startswith(".env.") and fname != ".env.example"):
                    excluded_seen.add(".env")
                    continue
                fpath = root_path / fname
                if fpath.suffix.lower() in EXCLUDED_SUFFIXES:
                    continue
                if fpath.resolve() == output_zip.resolve():
                    continue
                arc = f"final_year_dl_project/{fpath.relative_to(REPO_ROOT).as_posix()}"
                zf.write(fpath, arcname=arc)
                file_count += 1

    os.replace(tmp_zip, output_zip)
    size_bytes = output_zip.stat().st_size
    return {
        "zip_path": str(output_zip),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024**2), 3),
        "file_count": file_count,
        "excluded_dirs_and_secrets": sorted(excluded_seen),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create clean lightweight Colab project zip.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT.parent / "disaster_ai_repo.zip",
        help="Destination zip path (default: ../disaster_ai_repo.zip).",
    )
    args = parser.parse_args()
    info = create_colab_zip(args.out)

    # Verify zero secret/data/model/venv entries leaked into zip and ml/data scripts ARE included
    with zipfile.ZipFile(args.out, "r") as zf:
        names = zf.namelist()
        bad = []
        for n in names:
            parts = n.split("/")
            if any(p in EXCLUDED_DIRS_ANYWHERE or p == ".env" for p in parts):
                bad.append(n)
            elif len(parts) > 2 and parts[1] in EXCLUDED_TOP_LEVEL_DIRS:
                bad.append(n)
        assert not bad, f"Unexpected excluded entries in zip: {bad[:10]}"
        assert "final_year_dl_project/ml/data/download_xbd.py" in names, "Missing ml/data/download_xbd.py!"
        assert "final_year_dl_project/ml/data/prepare_xbd.py" in names, "Missing ml/data/prepare_xbd.py!"

    print(f"Created zip: {info['zip_path']}")
    print(f"Size: {info['size_mb']} MB ({info['size_bytes']} bytes), files: {info['file_count']}")
    print(f"Verified excluded: {info['excluded_dirs_and_secrets']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
