# 01_convert_mat_to_txt.py
# Convert ShanghaiTech GT_*.mat to ground-truth-txt/*.txt (each line: x y)

import os
from pathlib import Path
from scipy.io import loadmat

REPO_ROOT = Path(Path(__file__).resolve().parents[1])

PART_A = Path((Path(__file__).resolve().parents[1] / "crowd_datasets/Shanghai/ShanghaiTech/part_A"))
PART_B = Path((Path(__file__).resolve().parents[1] / "crowd_datasets/Shanghai/ShanghaiTech/part_B"))


def extract_points_shanghaitech(mat_path: Path):
    """
    ShanghaiTech format typically stores:
      image_info -> location -> Nx2 points
    """
    mat = loadmat(str(mat_path))
    if "image_info" not in mat:
        raise KeyError(f"'image_info' not found in {mat_path}. Keys={list(mat.keys())}")

    # This indexing matches the common ShanghaiTech annotation structure
    pts = mat["image_info"][0, 0][0, 0][0]  # Nx2
    return pts


def convert_one_split(part_root: Path, split_name: str):
    """
    split_name: 'train_data' or 'test_data'
    Expects:
      {split_name}/images/*.jpg
      {split_name}/ground-truth/GT_IMG_*.mat
    Produces:
      {split_name}/ground-truth-txt/IMG_*.txt
    """
    img_dir = part_root / split_name / "images"
    mat_dir = part_root / split_name / "ground-truth"
    out_dir = part_root / split_name / "ground-truth-txt"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        raise FileNotFoundError(f"Missing folder: {img_dir}")
    if not mat_dir.exists():
        raise FileNotFoundError(f"Missing folder: {mat_dir}")

    jpgs = sorted(img_dir.glob("*.jpg"))
    if len(jpgs) == 0:
        raise RuntimeError(f"No .jpg found in {img_dir}")

    converted = 0
    for img_path in jpgs:
        base = img_path.stem  # IMG_1
        mat_path = mat_dir / f"GT_{base}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"Missing mat for {img_path.name}: {mat_path}")

        pts = extract_points_shanghaitech(mat_path)

        out_txt = out_dir / f"{base}.txt"
        with out_txt.open("w", encoding="utf-8") as f:
            for x, y in pts:
                f.write(f"{float(x)} {float(y)}\n")

        converted += 1

    print(f"[OK] {part_root.name} {split_name}: {converted} files -> {out_dir}")


def convert_part(part_root: Path):
    print(f"\n=== Converting {part_root} ===")
    convert_one_split(part_root, "train_data")
    convert_one_split(part_root, "test_data")


def main():
    convert_part(PART_A)
    convert_part(PART_B)
    print("\nDone. You should now have ground-truth-txt folders for Part A and Part B.")


if __name__ == "__main__":
    main()
