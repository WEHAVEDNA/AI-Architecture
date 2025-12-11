import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PC_TRACE_EVAL_CSV = "models/pc_trace_eval.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------
# Helpers
# ---------------------------

def load_eval_df(path=PC_TRACE_EVAL_CSV):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    df = pd.read_csv(path)

    # Ensure pc1/pc2 exist
    for col in ["pc1", "pc2"]:
        if col not in df.columns:
            raise RuntimeError(f"{col} missing in {path}; did you save PCs into the eval CSV?")
    return df


def save_fig(name):
    """Save to figures/ directory without showing the figure."""
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"[saved] {path}")
    plt.close()


def available_metrics(df):
    """
    Pick all metrics that have both:
      - a ground truth column: metric
      - a prediction column: pred_metric
    """
    candidates = [
        "mean_power",
        "p95_power",
        "mean_temp",
        "max_temp",
        "energy_j",
        "duration_sec",
        "P_idle",
        "alpha",
        "beta",
    ]

    mets = []
    for m in candidates:
        if m in df.columns and f"pred_{m}" in df.columns:
            mets.append(m)
    return mets


def compute_basic_stats(df, metric):
    y_true = df[metric].values
    y_pred = df[f"pred_{metric}"].values

    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return None

    residuals = y_pred - y_true

    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    if np.var(y_true) > 0:
        r2 = 1.0 - np.sum(residuals**2) / np.sum((y_true - np.mean(y_true))**2)
    else:
        r2 = np.nan

    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs(residuals / y_true)) * 100.0
    if np.isnan(mape):
        mape = np.nan

    return {
        "n": len(y_true),
        "mean_true": float(np.mean(y_true)),
        "mean_pred": float(np.mean(y_pred)),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
    }


# ---------------------------
# Plot functions
# ---------------------------

def parity_plot(df, metric):
    col_pred = f"pred_{metric}"
    if metric not in df.columns or col_pred not in df.columns:
        print(f"[skip] missing columns for parity plot of {metric}")
        return

    actual = df[metric].values
    pred = df[col_pred].values

    mask = ~np.isnan(actual) & ~np.isnan(pred)
    actual = actual[mask]
    pred = pred[mask]

    if len(actual) == 0:
        print(f"[skip] no valid data for {metric} parity plot")
        return

    plt.figure(figsize=(6, 6))
    plt.scatter(actual, pred, alpha=0.7)

    min_v = np.nanmin([actual.min(), pred.min()])
    max_v = np.nanmax([actual.max(), pred.max()])
    plt.plot([min_v, max_v], [min_v, max_v], "k--", linewidth=1)

    stats = compute_basic_stats(df, metric)
    if stats is not None:
        subtitle = f"MAE={stats['mae']:.2f}, RMSE={stats['rmse']:.2f}, R²={stats['r2']:.3f}"
    else:
        subtitle = ""

    plt.xlabel(f"Actual {metric}")
    plt.ylabel(f"Predicted {metric}")
    plt.title(f"Parity plot for {metric}\n{subtitle}")
    plt.grid(True)

    save_fig(f"parity_{metric}.png")


def residual_vs_pc(df, metric, pc_col="pc1"):
    col_res = f"residual_{metric}"
    if col_res not in df.columns:
        print(f"[skip] {col_res} missing; cannot plot residual vs {pc_col} for {metric}")
        return

    if pc_col not in df.columns:
        print(f"[skip] {pc_col} missing; cannot plot residual vs {pc_col}")
        return

    residual = df[col_res].values
    pc = df[pc_col].values

    mask = ~np.isnan(residual) & ~np.isnan(pc)
    residual = residual[mask]
    pc = pc[mask]

    if len(pc) == 0:
        print(f"[skip] no valid data for residual vs {pc_col} ({metric})")
        return

    plt.figure(figsize=(7, 4))
    plt.axhline(0.0, color="k", linestyle="--", linewidth=1)
    plt.scatter(pc, residual, alpha=0.8)

    plt.xlabel(pc_col.upper())
    plt.ylabel(f"Residual (pred - actual) {metric}")
    plt.title(f"Residual vs {pc_col.upper()} for {metric}")
    plt.grid(True)

    save_fig(f"residual_{pc_col}_{metric}.png")


def pc_scatter_colored(df, metric, kind="residual"):
    if kind == "residual":
        col = f"residual_{metric}"
        label = f"Residual {metric}"
        fname_prefix = "pc_scatter_residual"
    else:
        col = f"trace_deviation_{metric}"
        label = f"Trace deviation {metric}"
        fname_prefix = "pc_scatter_deviation"

    if col not in df.columns:
        print(f"[warn] Column {col} missing; skipping {kind} scatter for {metric}.")
        return

    if "pc1" not in df.columns or "pc2" not in df.columns:
        print("[skip] pc1/pc2 missing; cannot do PC scatter")
        return

    vals = df[col].values
    pc1 = df["pc1"].values
    pc2 = df["pc2"].values

    mask = ~np.isnan(vals) & ~np.isnan(pc1) & ~np.isnan(pc2)
    vals = vals[mask]
    pc1 = pc1[mask]
    pc2 = pc2[mask]

    if len(vals) == 0:
        print(f"[skip] no valid data for PC scatter ({kind}, {metric})")
        return

    plt.figure(figsize=(7, 5))
    sc = plt.scatter(pc1, pc2, c=vals, cmap="coolwarm", s=80, alpha=0.9)
    plt.colorbar(sc, label=label)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"PC1–PC2 space colored by {label}")
    plt.grid(True)

    save_fig(f"{fname_prefix}_{metric}.png")


def residual_histogram(df, metric):
    col_res = f"residual_{metric}"
    if col_res not in df.columns:
        print(f"[skip] {col_res} missing; cannot plot residual histogram for {metric}")
        return

    residual = df[col_res].values
    residual = residual[~np.isnan(residual)]

    if len(residual) == 0:
        print(f"[skip] no residual data for histogram ({metric})")
        return

    plt.figure(figsize=(6, 4))
    plt.hist(residual, bins=20, alpha=0.8)
    plt.axvline(0.0, color="k", linestyle="--", linewidth=1)

    stats = compute_basic_stats(df, metric)
    if stats is not None:
        subtitle = f"mean={np.mean(residual):.2f}, std={np.std(residual):.2f}"
    else:
        subtitle = ""

    plt.xlabel(f"Residual (pred - actual) {metric}")
    plt.ylabel("Count")
    plt.title(f"Residual histogram for {metric}\n{subtitle}")
    plt.grid(True)

    save_fig(f"residual_hist_{metric}.png")


def run_plots_for_metric(df, metric):
    print(f"\n=== Metric: {metric} ===")
    stats = compute_basic_stats(df, metric)
    if stats is not None:
        print(
            f"  n={stats['n']}, "
            f"mean_true={stats['mean_true']:.3f}, "
            f"mean_pred={stats['mean_pred']:.3f}, "
            f"MAE={stats['mae']:.3f}, "
            f"RMSE={stats['rmse']:.3f}, "
            f"R²={stats['r2']:.4f}, "
            f"MAPE={stats['mape']:.2f}%"
        )
    else:
        print("  [warn] not enough valid samples for stats")

    parity_plot(df, metric)
    residual_vs_pc(df, metric, pc_col="pc1")
    residual_vs_pc(df, metric, pc_col="pc2")
    pc_scatter_colored(df, metric, kind="residual")
    pc_scatter_colored(df, metric, kind="deviation")
    residual_histogram(df, metric)


# ---------------------------
# Main
# ---------------------------

def main():
    df = load_eval_df()
    print(f"Loaded {len(df)} rows from {PC_TRACE_EVAL_CSV}")

    mets = available_metrics(df)
    if not mets:
        print("No compatible metrics (with both actual + pred_*) found in eval CSV.")
        return

    print("Will visualize metrics:", ", ".join(mets))

    for metric in mets:
        run_plots_for_metric(df, metric)


if __name__ == "__main__":
    main()
