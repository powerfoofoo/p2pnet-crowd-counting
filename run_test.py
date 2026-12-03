# Produces 3 images:
# 1) pred overlay (red dots) + predicted count
# 2) pred points-only (black bg + red dots)
# 3) gt overlay (green dots) + gt count

import argparse
import os
import warnings
from pathlib import Path

import torch
import torchvision.transforms as standard_transforms
import numpy as np
from PIL import Image
import cv2

from models import build_model

warnings.filterwarnings("ignore")


# ====== YOUR PATHS (already filled) ======
DEFAULT_WEIGHT_PATH = str(Path(__file__).resolve().parent / "weights/best_mae3.pth")
DEFAULT_IMG_PATH    = str(Path(__file__).resolve().parent / "demo/IMG_2.jpg")
DEFAULT_GT_PATH     = str(Path(__file__).resolve().parent / "demo/IMG_2.txt")
DEFAULT_OUT_DIR     = str(Path(__file__).resolve().parent / "output_demo")


def get_args_parser():
    parser = argparse.ArgumentParser("P2PNet inference + GT visualization", add_help=False)

    # MUST match training
    parser.add_argument("--backbone", default="vgg16_bn", type=str,
                        help="Backbone used in training (baseline is vgg16_bn)")
    parser.add_argument("--row", default=2, type=int, help="row number of anchor points")
    parser.add_argument("--line", default=2, type=int, help="line number of anchor points")

    parser.add_argument("--output_dir", default=DEFAULT_OUT_DIR, type=str,
                        help="Where to save output images")
    parser.add_argument("--weight_path", default=DEFAULT_WEIGHT_PATH, type=str,
                        help="Path to trained weights (.pth)")

    parser.add_argument("--img_path", default=DEFAULT_IMG_PATH, type=str,
                        help="Path to the input image")
    parser.add_argument("--gt_path", default=DEFAULT_GT_PATH, type=str,
                        help="Path to the GT txt (Part-B ground-truth-txt)")

    parser.add_argument("--gpu_id", default=0, type=int, help="GPU id (only used if CUDA available)")
    parser.add_argument("--threshold", default=0.7, type=float, help="Score threshold for predicted points")
    parser.add_argument("--point_size", default=5, type=int, help="Radius for drawing points; 0 = auto scale")

    return parser


def read_gt_points_txt(txt_path: str):
    """
    Robust for lines like:
      x y
      x,y
      x y 1
      x,y,1
    """
    pts = []
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
                pts.append((x, y))
            except Exception:
                continue
    return pts


def auto_point_radius(img_size, user_radius: int):
    if user_radius and user_radius > 0:
        return int(user_radius)
    return max(2, int(min(img_size) * 0.003))


def put_count_text(img_bgr, text: str):
    out = img_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2
    x, y = 12, 32
    cv2.putText(out, text, (x, y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(out, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def main(args):
    print(args)

    # ---- Device ----
    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        device = torch.device("cuda")
        print(f"[Device] CUDA available ✅  Using GPU id: {args.gpu_id}")
    else:
        device = torch.device("cpu")
        print("[Device] CUDA not available ❌  Running on CPU")

    # ---- Check paths ----
    if not os.path.exists(args.weight_path):
        raise FileNotFoundError(f"Weight file not found: {args.weight_path}")
    if not os.path.exists(args.img_path):
        raise FileNotFoundError(f"Image not found: {args.img_path}")
    if not os.path.exists(args.gt_path):
        raise FileNotFoundError(f"GT txt not found: {args.gt_path}")

    # ---- Load checkpoint first ----
    checkpoint = torch.load(args.weight_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)

    # handle DataParallel checkpoints that have "module." prefix
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}

    # ---- Build the RIGHT architecture automatically ----
    model = build_model(args, training=False, state_dict=state, model_name="auto")
    model.to(device)

    # ---- Load weights (strict=True is good to catch real mismatches) ----
    model.load_state_dict(state, strict=True)
    model.eval()

    # ---- Transform ----
    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225]),
    ])

    # ---- Load + resize image ----
    img_raw = Image.open(args.img_path).convert("RGB")
    w, h = img_raw.size
    new_w = max(128, (w // 128) * 128)
    new_h = max(128, (h // 128) * 128)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    img_raw = img_raw.resize((new_w, new_h), resample)

    img_tensor = transform(img_raw)
    samples = torch.tensor(img_tensor).unsqueeze(0).to(device)

    # ---- Inference ----
    with torch.no_grad():
        outputs = model(samples)
        scores = torch.nn.functional.softmax(outputs["pred_logits"], -1)[:, :, 1][0]
        pred_points = outputs["pred_points"][0]

    keep = scores > float(args.threshold)
    points = pred_points[keep].detach().cpu().numpy().tolist()
    pred_cnt = int(keep.sum().item())

    # ---- Draw prediction ----
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    size = auto_point_radius(img_raw.size, args.point_size)

    img_bgr = cv2.cvtColor(np.array(img_raw), cv2.COLOR_RGB2BGR)
    pred_overlay = img_bgr.copy()
    pred_points_only = np.zeros_like(img_bgr)

    for (x, y) in points:
        pred_overlay = cv2.circle(pred_overlay, (int(x), int(y)), size, (0, 0, 255), -1)   # red
        pred_points_only = cv2.circle(pred_points_only, (int(x), int(y)), size, (0, 0, 255), -1)

    pred_overlay = put_count_text(pred_overlay, f"Pred Count: {pred_cnt} (thr={args.threshold})")

    pred_overlay_path = out_dir / f"pred_overlay_{pred_cnt}.jpg"
    pred_points_only_path = out_dir / f"pred_points_only_{pred_cnt}.jpg"

    cv2.imwrite(str(pred_overlay_path), pred_overlay)
    cv2.imwrite(str(pred_points_only_path), pred_points_only)

    # ---- Draw ground truth ----
    gt_pts = read_gt_points_txt(args.gt_path)
    gt_cnt = len(gt_pts)

    gt_overlay = img_bgr.copy()
    for (x, y) in gt_pts:
        gt_overlay = cv2.circle(gt_overlay, (int(x), int(y)), size, (0, 255, 0), -1)  # green

    gt_overlay = put_count_text(gt_overlay, f"GT Count: {gt_cnt}")

    gt_overlay_path = out_dir / f"gt_overlay_{gt_cnt}.jpg"
    cv2.imwrite(str(gt_overlay_path), gt_overlay)

    print(f"\n[Pred] Predicted count: {pred_cnt}")
    print(f"[GT]   Ground-truth count: {gt_cnt}")
    print("\nSaved 3 images to:")
    print(f"1) {pred_overlay_path}")
    print(f"2) {pred_points_only_path}")
    print(f"3) {gt_overlay_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("P2PNet inference + GT", parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
