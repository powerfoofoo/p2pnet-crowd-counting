# 03_train_baseline_SHHA_full.py
# Full training run for SHHA (creates required folders before running)

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(Path(__file__).resolve().parents[1])
DATA_ROOT = str((Path(__file__).resolve().parents[1] / "crowd_datasets/Shanghai/ShanghaiTech/part_A"))

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def main():
    # --- make sure output folders exist ---
    logs_dir = REPO_ROOT / "logs"
    weights_dir = REPO_ROOT / "weights"
    ensure_dir(logs_dir)
    ensure_dir(weights_dir)

    train_py = str(REPO_ROOT / "train.py")

    args = [
        sys.executable, train_py,
        "--data_root", DATA_ROOT,
        "--dataset_file", "SHHA",
        "--epochs", "100",
        "--lr_drop", "40",
        "--output_dir", str(logs_dir),
        "--checkpoints_dir", str(weights_dir),
        "--tensorboard_dir", str(logs_dir),
        "--lr", "0.0001",
        "--lr_backbone", "0.00001",
        "--batch_size", "8",
        "--eval_freq", "1",
        "--gpu_id", "0",
    ]

    print("Running:", " ".join(args))
    subprocess.run(args, cwd=str(REPO_ROOT), check=True)

if __name__ == "__main__":
    main()
