"""Generate Google Colab T4 GPU notebooks that execute the exact repo training scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

from ml.data.common import REPO_ROOT


def _build_colab_notebook(
    title: str,
    model_key: str,
    prep_commands: list[str],
    train_command: str,
    output_subdir: str,
) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            f"# {title} (Google Colab T4 GPU)\n\n"
            "This notebook mounts Google Drive, installs dependencies from the repository, "
            "downloads and prepares the public datasets, runs full GPU training using the exact "
            "YAML-driven repo scripts, and saves checkpoints + reports back to Google Drive.\n\n"
            "> **License reminder:** xBD is licensed under **CC BY-NC-SA 4.0** (non-commercial academic use)."
        ),
        nbf.v4.new_code_cell(
            "# 1. Verify T4 GPU & mount Google Drive\n"
            "import torch\n"
            "from google.colab import drive\n\n"
            "!nvidia-smi\n"
            "assert torch.cuda.is_available(), 'Enable GPU runtime: Runtime -> Change runtime type -> T4 GPU'\n"
            "drive.mount('/content/drive')"
        ),
        nbf.v4.new_code_cell(
            "# 2. Clone or update your repository\n"
            "import os\n\n"
            "REPO_URL = 'https://github.com/<YOUR_USER>/<YOUR_REPO>.git'  # Update before running\n"
            "REPO_DIR = '/content/disaster-ai'\n"
            "if not os.path.exists(REPO_DIR):\n"
            "    !git clone {REPO_URL} {REPO_DIR}\n"
            "%cd {REPO_DIR}\n"
            "!pip install -q -r ml/requirements.txt"
        ),
        nbf.v4.new_code_cell(
            "# 3. Configure Kaggle credentials (upload kaggle.json or access_token to Drive)\n"
            "import os\n"
            "import shutil\n\n"
            "os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)\n"
            "# Option A: copy access_token from Google Drive\n"
            "DRIVE_TOKEN = '/content/drive/MyDrive/kaggle_access_token'\n"
            "if os.path.exists(DRIVE_TOKEN):\n"
            "    shutil.copy2(DRIVE_TOKEN, os.path.expanduser('~/.kaggle/access_token'))\n"
            "    os.chmod(os.path.expanduser('~/.kaggle/access_token'), 0o600)\n"
            "print('Kaggle token ready:', os.path.exists(os.path.expanduser('~/.kaggle/access_token')))"
        ),
        nbf.v4.new_code_cell(
            "# 4. Download and prepare datasets\n" + "\n".join(f"!{cmd}" for cmd in prep_commands)
        ),
        nbf.v4.new_code_cell(
            f"# 5. Full GPU training ({model_key})\n"
            f"!{train_command}"
        ),
        nbf.v4.new_code_cell(
            "# 6. Persist trained checkpoints and reports to Google Drive\n"
            "import shutil\n\n"
            f"DRIVE_OUT = '/content/drive/MyDrive/disaster_ai_outputs/{output_subdir}'\n"
            f"shutil.copytree('{output_subdir}', DRIVE_OUT + '/models', dirs_exist_ok=True)\n"
            f"shutil.copytree('reports/{model_key}', DRIVE_OUT + '/reports', dirs_exist_ok=True)\n"
            "print('Saved checkpoints & metrics to', DRIVE_OUT)"
        ),
    ]
    nb["cells"] = cells
    return nb


def _build_all_in_one_notebook() -> nbf.NotebookNode:
    """Build notebooks/colab_train_all.ipynb with Cell 0 GPU check, zip/Secret setup, and resume support."""
    nb = nbf.v4.new_notebook()
    cells = [
        # Cell 0: strictly check GPU first and stop clearly if missing
        nbf.v4.new_code_cell(
            "# CELL 0: GPU Preflight Check (stops immediately if no CUDA GPU is attached)\n"
            "import subprocess\n\n"
            "import torch\n\n"
            "smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)\n"
            "if smi.returncode == 0:\n"
            "    print(smi.stdout.strip())\n"
            "else:\n"
            "    print('nvidia-smi unavailable')\n\n"
            "if not torch.cuda.is_available():\n"
            "    raise SystemExit(\n"
            "        'STOPPED: No CUDA GPU detected. '\n"
            "        'In Google Colab click Runtime -> Change runtime type -> T4 GPU, then re-run Cell 0.'\n"
            "    )\n\n"
            "props = torch.cuda.get_device_properties(0)\n"
            "vram_gb = props.total_memory / (1024 ** 3)\n"
            "print(f'GPU OK: {props.name} ({vram_gb:.2f} GB VRAM), CUDA {torch.version.cuda}, torch {torch.__version__}')"
        ),
        nbf.v4.new_markdown_cell(
            "# Disaster Response AI — Full T4 Training Pipeline\n\n"
            "Runs top-to-bottom on a free Google Colab T4 GPU with per-epoch Drive checkpointing and resume.\n\n"
            "### Sensible T4 Training Limits & Time Estimates\n"
            "*(Measured baseline on CPU-only host: ResNet50 batch=8 224x224 = `4.275 s/batch`; YOLOv8s 640x640 = `0.485 s/img`. Below T4 durations are **estimates** assuming ~20-30x AMP FP16 speedup on a 16 GB T4.)*\n\n"
            "| Order | Model | Dataset (Splits) | Img Size | Epochs (Patience) | Batch | Estimated T4 Time |\n"
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
            "| 1 | Damage Classifier (`ResNet50`) | `xbd_crops` (106,189 train / 17,387 val) | `224` | `phase1=4, phase2=6` (total `10`, patience `5`) | `64` | **~20–40 min (estimate)** |\n"
            "| 2 | Survivor Detector (`YOLOv8s`) | `visdrone_person` (6,471) -> `sard_person` (4,041) | `640` | `stage1=15, stage2=15` (patience `8`) | `16` | **~25–37 min (estimate)** |\n"
            "| 3 | Building Detector (`YOLOv8s`) | `xbd_buildings` (1,737 train / 545 val) | `640` | `25` (patience `10`) | `16` | **~10–18 min (estimate)** |\n\n"
            "- **Dataset download + prep into `/content` (NOT Drive):** ~15–25 min estimated.\n"
            "- **How to create the lightweight upload zip on Windows** (excludes `data/`, `models/`, `.venv/`, `node_modules/`, `.env`):\n"
            "```powershell\n"
            "tar -a -cf ..\\disaster_ai_repo.zip --exclude=data --exclude=models --exclude=.venv --exclude=\"services/*/.venv\" --exclude=\"frontend/node_modules\" --exclude=.git --exclude=.cache --exclude=runs --exclude=.env --exclude=logs *\n"
            "```"
        ),
        nbf.v4.new_code_cell(
            "# CELL 1: Mount Google Drive and unpack uploaded project zip (without data/ and models/)\n"
            "import os\n"
            "import zipfile\n"
            "from pathlib import Path\n\n"
            "from google.colab import drive, files\n\n"
            "drive.mount('/content/drive')\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/disaster_ai_models')\n"
            "CKPT_ROOT = DRIVE_ROOT / '_checkpoints'\n"
            "DRIVE_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "CKPT_ROOT.mkdir(parents=True, exist_ok=True)\n\n"
            "WORK_ROOT = Path('/content/disaster_ai_repo')\n"
            "\n"
            "def find_repo_root(search_dir: Path) -> Path | None:\n"
            "    for p in [search_dir, *search_dir.rglob('*')]:\n"
            "        if p.is_dir() and (p / 'ml' / 'training' / 'train_damage_classifier.py').is_file():\n"
            "            return p\n"
            "    return None\n\n"
            "repo = find_repo_root(WORK_ROOT) if WORK_ROOT.exists() else None\n"
            "if repo is None:\n"
            "    zip_candidates = sorted(Path('/content').glob('*.zip')) + sorted(Path('/content/drive/MyDrive').glob('*disaster*.zip'))\n"
            "    if not zip_candidates:\n"
            "        print('Upload your lightweight project zip (created without data/ and models/)...')\n"
            "        uploaded = files.upload()\n"
            "        if not uploaded:\n"
            "            raise SystemExit('STOPPED: No project zip uploaded.')\n"
            "        zip_path = Path('/content') / next(iter(uploaded.keys()))\n"
            "    else:\n"
            "        zip_path = zip_candidates[0]\n"
            "        print(f'Found existing zip: {zip_path}')\n"
            "    WORK_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "    with zipfile.ZipFile(zip_path, 'r') as zf:\n"
            "        zf.extractall(WORK_ROOT)\n"
            "    repo = find_repo_root(WORK_ROOT)\n"
            "    if repo is None:\n"
            "        raise RuntimeError(f'Could not find ml/training/train_damage_classifier.py inside {WORK_ROOT}')\n\n"
            "assert str(repo).startswith('/content/') and not str(repo).startswith('/content/drive'), (\n"
            "    f'Repo and datasets MUST live under /content (not Google Drive): {repo}'\n"
            ")\n"
            "os.chdir(repo)\n"
            "os.environ['PYTHONPATH'] = f\"{repo}:{repo / 'shared'}\"\n"
            "print('REPO_DIR:', repo)\n"
            "print('DRIVE_ROOT:', DRIVE_ROOT)"
        ),
        nbf.v4.new_code_cell(
            "# CELL 2: Install repo requirements while preserving Colab CUDA PyTorch\n"
            "import subprocess\n"
            "from pathlib import Path\n\n"
            "import torch\n\n"
            "req_lines = [\n"
            "    ln.strip() for ln in Path('ml/requirements.txt').read_text(encoding='utf-8').splitlines()\n"
            "    if ln.strip() and not ln.strip().startswith('#')\n"
            "    and not ln.strip().startswith('--extra-index-url')\n"
            "    and not ln.strip().startswith('torch')\n"
            "    and not ln.strip().startswith('-e ')\n"
            "]\n"
            "filtered_req = Path('/tmp/colab_ml_reqs.txt')\n"
            "filtered_req.write_text('\\n'.join(req_lines) + '\\n', encoding='utf-8')\n"
            "subprocess.run(['pip', 'install', '-q', '-r', str(filtered_req)], check=True)\n"
            "subprocess.run(['pip', 'install', '-q', '--no-deps', '-e', './shared'], check=True)\n"
            "assert torch.cuda.is_available(), 'CUDA PyTorch became unavailable after pip install!'\n"
            "print('Dependencies installed. CUDA OK:', torch.cuda.get_device_name(0))"
        ),
        nbf.v4.new_code_cell(
            "# CELL 3: Load Kaggle credentials from Colab Secrets (never typed or printed)\n"
            "import json\n"
            "import os\n"
            "from pathlib import Path\n\n"
            "from google.colab import userdata\n\n\n"
            "def _secret(name: str) -> str:\n"
            "    try:\n"
            "        return (userdata.get(name) or '').strip()\n"
            "    except Exception:\n"
            "        return ''\n\n"
            "kaggle_dir = Path.home() / '.kaggle'\n"
            "kaggle_dir.mkdir(parents=True, exist_ok=True)\n\n"
            "tok = _secret('KAGGLE_API_TOKEN')\n"
            "k_user = _secret('KAGGLE_USERNAME')\n"
            "k_key = _secret('KAGGLE_KEY')\n\n"
            "if tok:\n"
            "    acc_path = kaggle_dir / 'access_token'\n"
            "    acc_path.write_text(tok, encoding='utf-8')\n"
            "    os.chmod(acc_path, 0o600)\n"
            "    os.environ['KAGGLE_API_TOKEN'] = tok\n"
            "    cred_mode = 'KAGGLE_API_TOKEN'\n"
            "elif k_user and k_key:\n"
            "    kj = kaggle_dir / 'kaggle.json'\n"
            "    kj.write_text(json.dumps({'username': k_user, 'key': k_key}), encoding='utf-8')\n"
            "    os.chmod(kj, 0o600)\n"
            "    os.environ['KAGGLE_USERNAME'] = k_user\n"
            "    os.environ['KAGGLE_KEY'] = k_key\n"
            "    cred_mode = 'KAGGLE_USERNAME+KAGGLE_KEY'\n"
            "else:\n"
            "    raise SystemExit(\n"
            "        'STOPPED: Kaggle secret missing. Add KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) '\n"
            "        'under Colab Secrets (left sidebar key icon) and enable Notebook access.'\n"
            "    )\n\n"
            "print(f'Kaggle credentials configured via Colab Secrets ({cred_mode}); secret values NOT printed.')"
        ),
        nbf.v4.new_code_cell(
            "# CELL 4: Download datasets to /content (NOT Drive), prepare splits, and verify counts\n"
            "import csv\n"
            "import json\n"
            "import shutil\n"
            "import subprocess\n"
            "from collections import Counter\n"
            "from pathlib import Path\n\n"
            "assert Path.cwd().as_posix().startswith('/content/') and not Path.cwd().as_posix().startswith('/content/drive')\n"
            "free_gb = shutil.disk_usage('/content').free / (1024 ** 3)\n"
            "print(f'/content free space before download: {free_gb:.2f} GB')\n"
            "if free_gb < 35:\n"
            "    raise SystemExit(f'STOPPED: Need >= 35 GB free under /content for raw + prepared xBD/VisDrone/SARD (found {free_gb:.2f} GB)')\n\n"
            "for mod in [\n"
            "    'ml.data.download_xbd',\n"
            "    'ml.data.download_visdrone',\n"
            "    'ml.data.download_sard',\n"
            "    'ml.data.prepare_xbd',\n"
            "    'ml.data.prepare_visdrone',\n"
            "    'ml.data.prepare_sard',\n"
            "]:\n"
            "    print(f'=== Running {mod} ===', flush=True)\n"
            "    subprocess.run(['python', '-m', mod], check=True)\n\n"
            "# Verify prepared counts directly\n"
            "for name in ('visdrone_person', 'sard_person', 'xbd_buildings'):\n"
            "    base = Path('data/processed') / name\n"
            "    summary = {}\n"
            "    for sp in ('train', 'val', 'test'):\n"
            "        imgs = sum(1 for _ in (base / 'images' / sp).glob('*') if _.is_file()) if (base / 'images' / sp).is_dir() else 0\n"
            "        lbls = sum(1 for _ in (base / 'labels' / sp).glob('*.txt')) if (base / 'labels' / sp).is_dir() else 0\n"
            "        summary[sp] = {'images': imgs, 'labels': lbls}\n"
            "    print(f'{name}: {json.dumps(summary)}')\n\n"
            "crop_counts = {'train': Counter(), 'val': Counter(), 'test': Counter()}\n"
            "with open('data/processed/xbd_crops/metadata.csv', encoding='utf-8') as f:\n"
            "    for row in csv.DictReader(f):\n"
            "        if row['split'] in crop_counts:\n"
            "            crop_counts[row['split']][row['label']] += 1\n"
            "print('xbd_crops:', json.dumps({k: dict(v) for k, v in crop_counts.items()}))\n"
            "xbd_sum = json.loads(Path('reports/data_checks/xbd_prep_summary.json').read_text(encoding='utf-8'))\n"
            "print('xBD leakage check:', json.dumps(xbd_sum['leakage_check']))"
        ),
        nbf.v4.new_code_cell(
            "# CELL 5: Train (1/3) ResNet50 Damage Severity Classifier (resumable per-epoch on Drive)\n"
            "import json\n"
            "import shutil\n"
            "import subprocess\n"
            "from pathlib import Path\n\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/disaster_ai_models')\n"
            "CKPT_DIR = DRIVE_ROOT / '_checkpoints' / 'damage_classifier'\n"
            "FINAL_DIR = DRIVE_ROOT / 'damage_classifier'\n"
            "FINAL_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "subprocess.run([\n"
            "    'python', '-m', 'ml.training.train_damage_classifier',\n"
            "    '--config', 'ml/training/configs/damage_classifier.yaml',\n"
            "    '--phase1-epochs', '4',\n"
            "    '--phase2-epochs', '6',\n"
            "    '--batch-size', '64',\n"
            "    '--num-workers', '2',\n"
            "    '--checkpoint-dir', str(CKPT_DIR),\n"
            "    '--resume',\n"
            "], check=True)\n\n"
            "for fname in ('best.pt', 'class_names.json', 'metrics.json', 'train_config_used.yaml'):\n"
            "    src = Path('models/damage_classifier') / fname\n"
            "    if src.is_file():\n"
            "        shutil.copy2(src, FINAL_DIR / fname)\n"
            "shutil.copytree('reports/damage_classifier', FINAL_DIR / 'reports', dirs_exist_ok=True)\n\n"
            "m = json.loads((FINAL_DIR / 'metrics.json').read_text(encoding='utf-8'))\n"
            "assert m.get('smoke_test') is False, 'Unexpected smoke_test marker on GPU run!'\n"
            "print('=== Saved ResNet50 Damage Classifier to', FINAL_DIR, '===')\n"
            "print(json.dumps(m['metrics'], indent=2))"
        ),
        nbf.v4.new_code_cell(
            "# CELL 6: Train (2/3) YOLOv8s Two-Stage Survivor Detector (VisDrone -> SARD, resumable on Drive)\n"
            "import json\n"
            "import shutil\n"
            "import subprocess\n"
            "from pathlib import Path\n\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/disaster_ai_models')\n"
            "CKPT_DIR = DRIVE_ROOT / '_checkpoints' / 'survivor_detector'\n"
            "FINAL_DIR = DRIVE_ROOT / 'survivor_detector'\n"
            "FINAL_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "subprocess.run([\n"
            "    'python', '-m', 'ml.training.train_survivor_detector',\n"
            "    '--config', 'ml/training/configs/survivor_detector.yaml',\n"
            "    '--stage1-epochs', '15',\n"
            "    '--stage2-epochs', '15',\n"
            "    '--imgsz', '640',\n"
            "    '--batch', '16',\n"
            "    '--checkpoint-dir', str(CKPT_DIR),\n"
            "    '--resume',\n"
            "], check=True)\n\n"
            "for fname in ('best.pt', 'config.json', 'metrics.json', 'train_config_used.yaml'):\n"
            "    src = Path('models/survivor_detector') / fname\n"
            "    if src.is_file():\n"
            "        shutil.copy2(src, FINAL_DIR / fname)\n"
            "shutil.copytree('reports/survivor_detector', FINAL_DIR / 'reports', dirs_exist_ok=True)\n\n"
            "m = json.loads((FINAL_DIR / 'metrics.json').read_text(encoding='utf-8'))\n"
            "assert m.get('smoke_test') is False, 'Unexpected smoke_test marker on GPU run!'\n"
            "print('=== Saved YOLOv8s Survivor Detector to', FINAL_DIR, '===')\n"
            "print(json.dumps(m['metrics'], indent=2))"
        ),
        nbf.v4.new_code_cell(
            "# CELL 7: Train (3/3) YOLOv8s Building Detector (xBD, resumable on Drive)\n"
            "import json\n"
            "import shutil\n"
            "import subprocess\n"
            "from pathlib import Path\n\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/disaster_ai_models')\n"
            "CKPT_DIR = DRIVE_ROOT / '_checkpoints' / 'building_detector'\n"
            "FINAL_DIR = DRIVE_ROOT / 'building_detector'\n"
            "FINAL_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "subprocess.run([\n"
            "    'python', '-m', 'ml.training.train_building_detector',\n"
            "    '--config', 'ml/training/configs/building_detector.yaml',\n"
            "    '--epochs', '25',\n"
            "    '--imgsz', '640',\n"
            "    '--batch', '16',\n"
            "    '--checkpoint-dir', str(CKPT_DIR),\n"
            "    '--resume',\n"
            "], check=True)\n\n"
            "for fname in ('best.pt', 'metrics.json', 'train_config_used.yaml'):\n"
            "    src = Path('models/building_detector') / fname\n"
            "    if src.is_file():\n"
            "        shutil.copy2(src, FINAL_DIR / fname)\n"
            "shutil.copytree('reports/building_detector', FINAL_DIR / 'reports', dirs_exist_ok=True)\n\n"
            "m = json.loads((FINAL_DIR / 'metrics.json').read_text(encoding='utf-8'))\n"
            "assert m.get('smoke_test') is False, 'Unexpected smoke_test marker on GPU run!'\n"
            "print('=== Saved YOLOv8s Building Detector to', FINAL_DIR, '===')\n"
            "print(json.dumps(m['metrics'], indent=2))"
        ),
        nbf.v4.new_code_cell(
            "# CELL 8: Zip final models/ bundle on Drive and print exact local copy-back steps\n"
            "import hashlib\n"
            "import zipfile\n"
            "from pathlib import Path\n\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/disaster_ai_models')\n"
            "ZIP_PATH = DRIVE_ROOT / 'disaster_ai_models_final.zip'\n"
            "subdirs = ['damage_classifier', 'survivor_detector', 'building_detector']\n\n"
            "with zipfile.ZipFile(ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n"
            "    for sub in subdirs:\n"
            "        sdir = DRIVE_ROOT / sub\n"
            "        assert (sdir / 'best.pt').is_file(), f'Missing {sdir / \"best.pt\"}'\n"
            "        for item in sorted(sdir.rglob('*')):\n"
            "            if item.is_file():\n"
            "                zf.write(item, arcname=item.relative_to(DRIVE_ROOT).as_posix())\n"
            "                if item.name == 'best.pt':\n"
            "                    h = hashlib.sha256(item.read_bytes()).hexdigest()[:16]\n"
            "                    print(f'{sub}/best.pt -> {item.stat().st_size / (1024**2):.2f} MB | sha256={h}')\n\n"
            "print(f'\\nCreated zip: {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024**2):.2f} MB)')\n"
            "print('\\n=== NEXT STEPS ON YOUR LOCAL WINDOWS MACHINE ===')\n"
            "print('1. Download disaster_ai_models_final.zip from Google Drive -> MyDrive/disaster_ai_models/')\n"
            "print('2. In PowerShell at d:\\\\final_year_dl_project run:')\n"
            "print('   .\\\\ml\\\\.venv\\\\Scripts\\\\python.exe scripts\\\\install_checkpoints.py --source C:\\\\Users\\\\<YOU>\\\\Downloads\\\\disaster_ai_models_final.zip')\n"
            "print('3. Start services cleanly with MOCK_MODE unset (MOCK_MODE=false) and run real-mode verification!')"
        ),
    ]
    nb["cells"] = cells
    return nb


def generate_all_notebooks() -> list[Path]:
    nb_dir = REPO_ROOT / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "colab_train_building_detector.ipynb",
            "Train YOLOv8s Building Detector (xBD)",
            "building_detector",
            ["python -m ml.data.download_xbd", "python -m ml.data.prepare_xbd"],
            "python -m ml.training.train_building_detector --config ml/training/configs/building_detector.yaml",
            "models/building_detector",
        ),
        (
            "colab_train_damage_classifier.ipynb",
            "Train ResNet50 Damage Severity Classifier (xBD)",
            "damage_classifier",
            ["python -m ml.data.download_xbd", "python -m ml.data.prepare_xbd"],
            "python -m ml.training.train_damage_classifier --config ml/training/configs/damage_classifier.yaml",
            "models/damage_classifier",
        ),
        (
            "colab_train_survivor_detector.ipynb",
            "Train Two-Stage YOLOv8s Survivor Detector (VisDrone + SARD)",
            "survivor_detector",
            [
                "python -m ml.data.download_visdrone",
                "python -m ml.data.download_sard",
                "python -m ml.data.prepare_visdrone",
                "python -m ml.data.prepare_sard",
            ],
            "python -m ml.training.train_survivor_detector --config ml/training/configs/survivor_detector.yaml",
            "models/survivor_detector",
        ),
    ]

    written: list[Path] = []
    for filename, title, key, prep_cmds, train_cmd, out_subdir in specs:
        nb = _build_colab_notebook(title, key, prep_cmds, train_cmd, out_subdir)
        out_path = nb_dir / filename
        nbf.write(nb, str(out_path))
        written.append(out_path)
        print(f"[notebooks] Generated {out_path.relative_to(REPO_ROOT).as_posix()}", flush=True)

    all_nb = _build_all_in_one_notebook()
    all_path = nb_dir / "colab_train_all.ipynb"
    nbf.write(all_nb, str(all_path))
    written.append(all_path)
    print(f"[notebooks] Generated {all_path.relative_to(REPO_ROOT).as_posix()}", flush=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Colab GPU training notebooks.")
    parser.parse_args()
    generate_all_notebooks()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
