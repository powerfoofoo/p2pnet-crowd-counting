# 02_make_list_files.py
# Create list files that the dataset loader hard-codes:
# Part A:
#   shanghai_tech_part_a_train.list
#   shanghai_tech_part_a_test.list
# Part B:
#   shanghai_tech_part_b_train.list
#   shanghai_tech_part_b_test.list

from pathlib import Path

PART_A = Path((Path(__file__).resolve().parents[1] / "crowd_datasets/Shanghai/ShanghaiTech/part_A"))
PART_B = Path((Path(__file__).resolve().parents[1] / "crowd_datasets/Shanghai/ShanghaiTech/part_B"))


def make_list(part_root: Path, split_dir: str, out_name: str):
    img_dir = part_root / split_dir / "images"
    gt_dir = part_root / split_dir / "ground-truth-txt"

    if not img_dir.exists():
        raise FileNotFoundError(f"Missing images folder: {img_dir}")
    if not gt_dir.exists():
        raise FileNotFoundError(f"Missing ground-truth-txt folder: {gt_dir} (run 01_convert_mat_to_txt.py first)")

    lines = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        base = img_path.stem
        gt_path = gt_dir / f"{base}.txt"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing txt for {img_path.name}: {gt_path}")

        # IMPORTANT: use forward slashes for consistency across code
        img_rel = f"{split_dir}/images/{img_path.name}"
        gt_rel = f"{split_dir}/ground-truth-txt/{gt_path.name}"
        lines.append(f"{img_rel} {gt_rel}")

    out_path = part_root / out_name
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out_path} with {len(lines)} lines")


def main():
    # Part A lists
    make_list(PART_A, "train_data", "shanghai_tech_part_a_train.list")
    make_list(PART_A, "test_data",  "shanghai_tech_part_a_test.list")

    # Part B lists (name them analogously)
    make_list(PART_B, "train_data", "shanghai_tech_part_b_train.list")
    make_list(PART_B, "test_data",  "shanghai_tech_part_b_test.list")

    print("\nDone. List files created in part_A and part_B roots.")


if __name__ == "__main__":
    main()
