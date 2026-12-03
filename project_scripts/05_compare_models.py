# compare_models_mae_mse_offset_labels.py
# Same as before, but allows custom annotation offsets so labels don't overlap.

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

CSV_1 = Path((Path(__file__).resolve().parents[1] / "logs/metrics_report/metrics_by_epoch_1.csv"))
CSV_2 = Path((Path(__file__).resolve().parents[1] / "logs/metrics_report/metrics_by_epoch_2.csv"))
CSV_3 = Path((Path(__file__).resolve().parents[1] / "logs/metrics_report/metrics_by_epoch_3.csv"))

MODELS = [
    ("Base Model (P2PNet)", CSV_1),
    ("Base Model + MSFF", CSV_2),
    ("Base Model + MSFF + SE", CSV_3),
]

OUT_DIR = Path((Path(__file__).resolve().parents[1] / "logs/metrics_report/compare_plots"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of these columns found: {candidates}\nAvailable: {list(df.columns)}")


def load_metrics(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    epoch_col = _find_col(df, ["epoch"])
    mae_col   = _find_col(df, ["test_mae", "mae"])
    mse_col   = _find_col(df, ["test_mse", "mse"])

    out = df[[epoch_col, mae_col, mse_col]].copy()
    out.columns = ["epoch", "test_mae", "test_mse"]

    out["epoch"] = pd.to_numeric(out["epoch"], errors="coerce").astype("Int64")
    out["test_mae"] = pd.to_numeric(out["test_mae"], errors="coerce")
    out["test_mse"] = pd.to_numeric(out["test_mse"], errors="coerce")

    out = out.dropna(subset=["epoch"]).sort_values("epoch")
    return out


def best_point(df: pd.DataFrame, metric_col: str):
    sub = df.dropna(subset=[metric_col])
    if sub.empty:
        return None, None
    idx = sub[metric_col].idxmin()
    return int(sub.loc[idx, "epoch"]), float(sub.loc[idx, metric_col])


def plot_compare(metric_col: str, title: str, ylabel: str, out_path: Path, ann_offsets: dict[str, tuple[int, int]]):
    plt.figure()

    for model_name, csv_path in MODELS:
        df = load_metrics(csv_path)

        # line
        plt.plot(df["epoch"], df[metric_col], label=model_name)

        # best marker + label
        be, bv = best_point(df, metric_col)
        if be is not None:
            plt.scatter([be], [bv], s=90, marker="o", edgecolors="black", linewidths=1.2, zorder=5)

            dx, dy = ann_offsets.get(model_name, (6, 6))  # default
            plt.annotate(
                f"ep {be}\n{bv:.2f}",
                xy=(be, bv),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9,
                ha="left" if dx >= 0 else "right"   # key: if dx negative, align right
            )

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    # Offsets for MAE label positions (BLUE text shifted left by making dx negative)
    mae_offsets = {
        "Base Model (P2PNet)": (-10, 8),      # BLUE -> move left
        "Base Model + MSFF": (-3, 9),         # ORANGE -> up/right a bit
        "Base Model + MSFF + SE": (10, 16),    # GREEN -> more up to avoid overlap
    }

    # You can reuse or tweak for MSE as well
    mse_offsets = {
        "Base Model (P2PNet)": (-40, 8),
        "Base Model + MSFF": (-2, 10),
        "Base Model + MSFF + SE": (10, 16),
    }

    plot_compare(
        metric_col="test_mae",
        title="TEST MAE vs Epoch (3 Models)",
        ylabel="MAE",
        out_path=OUT_DIR / "compare_test_mae.png",
        ann_offsets=mae_offsets
    )

    plot_compare(
        metric_col="test_mse",
        title="TEST MSE vs Epoch (3 Models)",
        ylabel="MSE",
        out_path=OUT_DIR / "compare_test_mse.png",
        ann_offsets=mse_offsets
    )

    print(f"[OK] Saved plots to: {OUT_DIR}")


if __name__ == "__main__":
    main()
