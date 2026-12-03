# 11_make_metrics_report_v4.py
# Robust log parser for CrowdCounting-P2PNet logs/run_log.txt
# Extracts TRAIN (loss, lr, time) and TEST (MAE/MSE) reliably.
# Produces CSV + plots + summary, and prints debug match counts.
#
# VERY CLEAR:
#   TRAIN_* metrics are from SHHA train_data (used to update weights).
#   TEST_*  metrics are from SHHA test_data (evaluation only, no weight updates).
#
# NOTE:
# - Your log shows loss/loss@ep == loss/loss_ce@ep (identical),
#   so we keep only ONE training loss curve: TRAIN_loss.

import re
import csv
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt


LOG_PATH = Path((Path(__file__).resolve().parents[1] / "logs/run_log.txt"))
OUT_DIR  = Path((Path(__file__).resolve().parents[1] / "logs/metrics_report"))
OUT_CSV  = OUT_DIR / "metrics_by_epoch.csv"
OUT_SUMMARY = OUT_DIR / "summary.txt"


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_float(s):
    try:
        return float(s)
    except Exception:
        return None

def fmt(x, nd=4):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)

def series(rows, key):
    xs, ys = [], []
    for r in rows:
        v = r.get(key)
        if isinstance(v, float):
            xs.append(r["epoch"])
            ys.append(v)
    return xs, ys

def plot_simple(x, y, title, xlabel, ylabel, out_path: Path,
                mark_best_epoch=None, mark_best_value=None, mark_label=None):
    plt.figure()
    plt.plot(x, y)

    if mark_best_epoch is not None and mark_best_value is not None:
        plt.scatter([mark_best_epoch], [mark_best_value])
        if mark_label:
            plt.text(mark_best_epoch, mark_best_value, f" {mark_label}", va="bottom")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    ensure_dir(out_path.parent)
    plt.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close()

def plot_dual(x1, y1, x2, y2, title, xlabel, ylabel, out_path: Path, label1, label2):
    plt.figure()
    plt.plot(x1, y1, label=label1)
    plt.plot(x2, y2, label=label2)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    ensure_dir(out_path.parent)
    plt.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close()


def main():
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"Cannot find log file: {LOG_PATH}")

    text = LOG_PATH.read_text(encoding="utf-8", errors="ignore")
    ensure_dir(OUT_DIR)

    # ---- Patterns ----
    pat_ep_time = re.compile(r"\[ep\s+(\d+)\]\[lr\s+([0-9.eE+-]+)\]\[([0-9.]+)s\]")
    pat_loss = re.compile(r"loss/loss@(\d+):\s*([0-9.]+)")

    # TEST metrics stored as metric/mae@k and metric/mse@k
    pat_metric_mae = re.compile(r"metric/mae@(\d+):\s*([0-9.]+)")
    pat_metric_mse = re.compile(r"metric/mse@(\d+):\s*([0-9.]+)")

    pat_params = re.compile(r"number of params:\s*([0-9]+)")

    # ---- Extract ----
    TRAIN_lr_by_ep, TRAIN_time_s_by_ep = {}, {}
    TRAIN_loss_by_ep = {}
    TEST_mae_by_evalidx, TEST_mse_by_evalidx = {}, {}

    for ep, lr, t in pat_ep_time.findall(text):
        ep = int(ep)
        TRAIN_lr_by_ep[ep] = safe_float(lr)
        TRAIN_time_s_by_ep[ep] = safe_float(t)

    for ep, v in pat_loss.findall(text):
        TRAIN_loss_by_ep[int(ep)] = safe_float(v)

    for k, v in pat_metric_mae.findall(text):
        TEST_mae_by_evalidx[int(k)] = safe_float(v)

    for k, v in pat_metric_mse.findall(text):
        TEST_mse_by_evalidx[int(k)] = safe_float(v)

    m = pat_params.search(text)
    num_params = int(m.group(1)) if m else None

    # ---- DEBUG COUNTS ----
    debug = {
        "TRAIN_epoch_time_matches": len(TRAIN_lr_by_ep),
        "TRAIN_loss_matches": len(TRAIN_loss_by_ep),
        "TEST_mae_metric_matches": len(TEST_mae_by_evalidx),
        "TEST_mse_metric_matches": len(TEST_mse_by_evalidx),
        "log_chars": len(text),
    }
    print("\n=== DEBUG PARSE COUNTS ===")
    for k, v in debug.items():
        print(f"{k}: {v}")

    # Mapping:
    # metric/mae@0 appears after epoch 1, so TEST at epoch ep uses eval_idx = ep-1
    def evalidx_to_epoch(k: int) -> int:
        return k + 1

    max_ep = 0
    if TRAIN_lr_by_ep:
        max_ep = max(max_ep, max(TRAIN_lr_by_ep.keys()))
    if TRAIN_loss_by_ep:
        max_ep = max(max_ep, max(TRAIN_loss_by_ep.keys()))
    if TEST_mae_by_evalidx:
        max_ep = max(max_ep, evalidx_to_epoch(max(TEST_mae_by_evalidx.keys())))

    # ---- Build rows ----
    rows = []
    TEST_best_mae_sofar = None
    TEST_best_mse_sofar = None

    for ep in range(max_ep + 1):
        eval_idx = ep - 1
        TEST_MAE = TEST_mae_by_evalidx.get(eval_idx) if eval_idx >= 0 else None
        TEST_MSE = TEST_mse_by_evalidx.get(eval_idx) if eval_idx >= 0 else None

        if TEST_MAE is not None:
            TEST_best_mae_sofar = TEST_MAE if TEST_best_mae_sofar is None else min(TEST_best_mae_sofar, TEST_MAE)
        if TEST_MSE is not None:
            TEST_best_mse_sofar = TEST_MSE if TEST_best_mse_sofar is None else min(TEST_best_mse_sofar, TEST_MSE)

        rows.append({
            "epoch": ep,

            # TRAIN (train_data)
            "TRAIN_lr": TRAIN_lr_by_ep.get(ep),
            "TRAIN_epoch_time_s": TRAIN_time_s_by_ep.get(ep),
            "TRAIN_loss": TRAIN_loss_by_ep.get(ep),

            # TEST (test_data)
            "TEST_MAE": TEST_MAE,
            "TEST_MSE": TEST_MSE,
            "TEST_best_MAE_sofar": TEST_best_mae_sofar,
            "TEST_best_MSE_sofar": TEST_best_mse_sofar,
        })

    # ---- Write CSV ----
    ensure_dir(OUT_CSV.parent)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ---- Best epochs ----
    test_rows = [r for r in rows if isinstance(r["TEST_MAE"], float) and isinstance(r["TEST_MSE"], float)]
    best_by_mae = min(test_rows, key=lambda r: r["TEST_MAE"]) if test_rows else None
    best_by_mse = min(test_rows, key=lambda r: r["TEST_MSE"]) if test_rows else None

    # ---- Timing stats ----
    time_vals = [r["TRAIN_epoch_time_s"] for r in rows if isinstance(r["TRAIN_epoch_time_s"], float)]
    med_time = median(time_vals) if time_vals else None
    max_time = max(time_vals) if time_vals else None

    # ---- Summary ----
    with OUT_SUMMARY.open("w", encoding="utf-8") as f:
        f.write("=== CrowdCounting-P2PNet Metrics Report (SHHA / Part A) ===\n\n")
        f.write(f"Log file: {LOG_PATH}\n")
        f.write(f"CSV output: {OUT_CSV}\n")
        f.write(f"Plots folder: {OUT_DIR}\n\n")

        f.write("TRAIN vs TEST (explicit):\n")
        f.write("  TRAIN_* metrics are computed on SHHA train_data and used to UPDATE model weights.\n")
        f.write("  TEST_*  metrics are computed on SHHA test_data for EVALUATION only (NO weight updates).\n\n")

        if num_params is not None:
            f.write(f"Model parameter count: {num_params}\n\n")

        f.write("Training runtime:\n")
        f.write(f"  median TRAIN epoch time (s): {fmt(med_time, 2)}\n")
        f.write(f"  max TRAIN epoch time (s): {fmt(max_time, 2)}\n\n")

        f.write("Best results on TEST set:\n")
        if best_by_mae:
            f.write(f"  Best TEST_MAE epoch: {best_by_mae['epoch']} | MAE={fmt(best_by_mae['TEST_MAE'],4)} | MSE={fmt(best_by_mae['TEST_MSE'],4)}\n")
        if best_by_mse:
            f.write(f"  Best TEST_MSE epoch: {best_by_mse['epoch']} | MSE={fmt(best_by_mse['TEST_MSE'],4)} | MAE={fmt(best_by_mse['TEST_MAE'],4)}\n")

        f.write("\nNote about loss values:\n")
        f.write("  Your log records loss/loss@ep and loss/loss_ce@ep as identical.\n")
        f.write("  Therefore, only TRAIN_loss is kept (single training loss curve).\n\n")

        f.write("DEBUG COUNTS:\n")
        for k, v in debug.items():
            f.write(f"  - {k}: {v}\n")

    # ---- Plots ----
    # TRAIN
    x_loss, y_loss = series(rows, "TRAIN_loss")
    if y_loss:
        plot_simple(x_loss, y_loss,
                    "TRAIN (train_data): Loss vs Epoch",
                    "Epoch", "Loss",
                    OUT_DIR / "TRAIN_loss.png")

    x_lr, y_lr = series(rows, "TRAIN_lr")
    if y_lr:
        plot_simple(x_lr, y_lr,
                    "TRAIN (train_data): Learning Rate vs Epoch",
                    "Epoch", "Learning Rate",
                    OUT_DIR / "TRAIN_lr.png")

    x_t, y_t = series(rows, "TRAIN_epoch_time_s")
    if y_t:
        plot_simple(x_t, y_t,
                    "TRAIN (train_data): Epoch Time vs Epoch",
                    "Epoch", "Time (s)",
                    OUT_DIR / "TRAIN_epoch_time.png")

    # TEST (with best markers)
    x_mae, y_mae = series(rows, "TEST_MAE")
    if y_mae and best_by_mae:
        plot_simple(x_mae, y_mae,
                    "TEST (test_data): MAE vs Epoch",
                    "Epoch", "MAE (lower is better)",
                    OUT_DIR / "TEST_MAE.png",
                    mark_best_epoch=best_by_mae["epoch"],
                    mark_best_value=best_by_mae["TEST_MAE"],
                    mark_label=f"best @ ep {best_by_mae['epoch']}")

    x_mse, y_mse = series(rows, "TEST_MSE")
    if y_mse and best_by_mse:
        plot_simple(x_mse, y_mse,
                    "TEST (test_data): MSE vs Epoch",
                    "Epoch", "MSE (lower is better)",
                    OUT_DIR / "TEST_MSE.png",
                    mark_best_epoch=best_by_mse["epoch"],
                    mark_best_value=best_by_mse["TEST_MSE"],
                    mark_label=f"best @ ep {best_by_mse['epoch']}")

    # Best-so-far curves
    x_bmae, y_bmae = series(rows, "TEST_best_MAE_sofar")
    if y_bmae:
        plot_simple(x_bmae, y_bmae,
                    "TEST (test_data): Best MAE so far",
                    "Epoch", "Best MAE so far",
                    OUT_DIR / "TEST_best_MAE_sofar.png")

    x_bmse, y_bmse = series(rows, "TEST_best_MSE_sofar")
    if y_bmse:
        plot_simple(x_bmse, y_bmse,
                    "TEST (test_data): Best MSE so far",
                    "Epoch", "Best MSE so far",
                    OUT_DIR / "TEST_best_MSE_sofar.png")

    # Combined TEST plot (nice overview)
    if y_mae and y_mse:
        plot_dual(x_mae, y_mae, x_mse, y_mse,
                  "TEST (test_data): MAE and MSE vs Epoch",
                  "Epoch", "Metric value",
                  OUT_DIR / "TEST_MAE_MSE.png",
                  "TEST_MAE", "TEST_MSE")

    print("\n[OK] Enhanced report generated:")
    print("CSV:", OUT_CSV)
    print("Summary:", OUT_SUMMARY)
    print("Plots:", OUT_DIR)
    if best_by_mae:
        print(f"Best TEST_MAE: ep {best_by_mae['epoch']} -> {best_by_mae['TEST_MAE']:.4f} (MSE {best_by_mae['TEST_MSE']:.4f})")


if __name__ == "__main__":
    main()
