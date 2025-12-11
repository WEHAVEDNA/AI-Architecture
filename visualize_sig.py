import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from mpl_toolkits.mplot3d import Axes3D


SIGNATURE_CSV = "signatures/all_signatures.csv"
CALIB_CSV = "models/pc_trace_calibration.csv"

PCA_MODEL_PATH = "models/pca_embedding.pkl"
FIG_DIR = "figures"

def merge_with_calibration(df_sigs):
    if not os.path.exists(CALIB_CSV):
        print(f"[calib] {CALIB_CSV} not found")
        return df_sigs

    calib = pd.read_csv(CALIB_CSV)
    if "trial_id" not in calib.columns:
        print("[calib] 'trial_id' missing in calibration CSV")
        return df_sigs

    cols_to_keep = ["trial_id", "mean_power", "mean_temp", "energy_j", "duration_sec"]
    cols_to_keep = [c for c in cols_to_keep if c in calib.columns]

    merged = df_sigs.merge(
        calib[cols_to_keep],
        on="trial_id",
        how="left",
        suffixes=("", "_calib"),
    )
    return merged

def load_signatures():
    if not os.path.exists(SIGNATURE_CSV):
        raise FileNotFoundError(f"{SIGNATURE_CSV} not found.")
    df = pd.read_csv(SIGNATURE_CSV)
    if "model_name" not in df.columns:
        raise RuntimeError("signatures CSV must contain 'model_name' column")
    if "trial_id" not in df.columns:
        df["trial_id"] = [f"trial_{i}" for i in range(len(df))]
    return df


def load_pca_bundle():
    if not os.path.exists(PCA_MODEL_PATH):
        raise FileNotFoundError(
            f"{PCA_MODEL_PATH} not found"
        )
    bundle = joblib.load(PCA_MODEL_PATH)
    return bundle["pca"], bundle["scaler"], bundle["feature_cols"]


def compute_pca_embeddings(df, pca, scaler, feature_cols):
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)
    return X_pca

def plot_pca_3d_colored_by_metric(df, X_pca, metric):
    os.makedirs(FIG_DIR, exist_ok=True)

    if metric not in df.columns:
        print(f"[3d-metric] '{metric}' missing, skipping.")
        return

    if X_pca.shape[1] < 3:
        print("[3d-metric] Need at least 3 PCA components.")
        return

    pc1, pc2, pc3 = X_pca[:, 0], X_pca[:, 1], X_pca[:, 2]
    vals = np.nan_to_num(df[metric].values.astype(float),
                         nan=np.nanmedian(df[metric].values))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(pc1, pc2, pc3,
                    c=vals, cmap="viridis",
                    s=70, alpha=0.9)

    cbar = plt.colorbar(sc)
    cbar.set_label(metric)

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(f"3D PCA (PC1–PC3) colored by {metric}")

    out = os.path.join(FIG_DIR, f"pca3d_by_{metric}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[3d-metric] Saved 3D PCA colored by {metric} → {out}")


def plot_pca_scatter_pair(df, X_pca, comp_x, comp_y, annotate_trials=False):
    os.makedirs(FIG_DIR, exist_ok=True)

    max_comp = max(comp_x, comp_y)
    if X_pca.shape[1] <= max_comp:
        print(f"cannot plot PC{comp_x+1} vs PC{comp_y+1}: not enough components")
        return

    pcx = X_pca[:, comp_x]
    pcy = X_pca[:, comp_y]

    models = df["model_name"].unique()

    cmap = plt.colormaps.get_cmap("tab20").resampled(len(models))
    colors = [cmap(i) for i in range(len(models))]

    plt.figure(figsize=(9, 7))

    for c, m in zip(colors, models):
        mask = df["model_name"] == m

        plt.scatter(
            pcx[mask],
            pcy[mask],
            label=m,
            s=50,
            alpha=0.8,
            color=c,
        )

        cx = pcx[mask].mean()
        cy = pcy[mask].mean()
        plt.scatter(cx, cy, marker="X", s=120, edgecolor="k", color=c)
        plt.text(cx + 0.02, cy + 0.02, f"{m} (centroid)", fontsize=9)

    if annotate_trials:
        for x, y, tid in zip(pcx, pcy, df["trial_id"].astype(str).tolist()):
            plt.text(x + 0.01, y + 0.01, tid, fontsize=7, alpha=0.7)

    plt.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
    plt.axvline(0, color="gray", linewidth=0.5, alpha=0.5)
    plt.xlabel(f"PC{comp_x+1}")
    plt.ylabel(f"PC{comp_y+1}")
    plt.title(f"Workload PCA Embedding (PC{comp_x+1} vs PC{comp_y+1})")
    plt.legend()
    plt.grid(alpha=0.3)

    out_fname = f"workloads_pca_pc{comp_x+1}_pc{comp_y+1}.png"
    out_path = os.path.join(FIG_DIR, out_fname)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved PCA scatter to {out_path}")


def plot_pca_scatter(df, X_pca, annotate_trials=False):
    plot_pca_scatter_pair(df, X_pca, 0, 1, annotate_trials=annotate_trials)



def plot_scores_bar(df):
    os.makedirs(FIG_DIR, exist_ok=True)

    metrics = ["compute_heavy_score", "memory_heavy_score", "tensor_core_likelihood"]
    metrics = [m for m in metrics if m in df.columns]
    if not metrics:
        print("No score columns found for bar chart; skipping.")
        return

    grouped = df.groupby("model_name")[metrics].mean().reset_index()

    x = np.arange(len(grouped))
    width = 0.25

    plt.figure(figsize=(10, 6))
    for i, m in enumerate(metrics):
        offset = (i - (len(metrics) - 1) / 2.0) * width
        plt.bar(x + offset, grouped[m].values, width, label=m)

    plt.xticks(x, grouped["model_name"], rotation=20)
    plt.ylabel("Score")
    plt.title("Average Workload Scores per Model")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    out_path = os.path.join(FIG_DIR, "workloads_scores_avg.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved score bar chart to {out_path}")

def plot_pca_scatter_3d(df, X_pca, annotate_trials=False):
    os.makedirs(FIG_DIR, exist_ok=True)

    if X_pca.shape[1] < 3:
        print("cannot plot PC1 vs PC2 vs PC3")
        return

    pc1 = X_pca[:, 0]
    pc2 = X_pca[:, 1]
    pc3 = X_pca[:, 2]

    models = df["model_name"].unique()

    cmap = plt.colormaps.get_cmap("tab20").resampled(len(models))
    colors = [cmap(i) for i in range(len(models))]

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    for c, m in zip(colors, models):
        mask = df["model_name"] == m

        ax.scatter(
            pc1[mask],
            pc2[mask],
            pc3[mask],
            label=m,
            s=50,
            alpha=0.8,
            color=c,
        )

        cx = pc1[mask].mean()
        cy = pc2[mask].mean()
        cz = pc3[mask].mean()
        ax.scatter(cx, cy, cz, marker="X", s=120, edgecolor="k", color=c)
        ax.text(cx + 0.02, cy + 0.02, cz + 0.02, f"{m} (centroid)", fontsize=9)

    if annotate_trials:
        for x, y, z, tid in zip(
            pc1, pc2, pc3, df["trial_id"].astype(str).tolist()
        ):
            ax.text(x + 0.01, y + 0.01, z + 0.01, tid, fontsize=7, alpha=0.7)

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("Workload PCA Embedding (PC1 vs PC2 vs PC3)")

    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1), borderaxespad=0.0)

    out_path = os.path.join(FIG_DIR, "workloads_pca_pc1_pc2_pc3_3d.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved PCA 3D scatter to {out_path}")

def plot_pca_scatter_colored_by_metric(df, X_pca, comp_x, comp_y, metric):

    os.makedirs(FIG_DIR, exist_ok=True)

    if metric not in df.columns:
        print(f"[metric-plot] '{metric}' not in df, skipping.")
        return

    max_comp = max(comp_x, comp_y)
    if X_pca.shape[1] <= max_comp:
        print(f"[metric-plot] cannot plot PC{comp_x+1} vs PC{comp_y+1}: not enough components")
        return

    pcx = X_pca[:, comp_x]
    pcy = X_pca[:, comp_y]

    vals = df[metric].values.astype(float)
    vals = np.nan_to_num(vals, nan=np.nanmedian(vals))

    plt.figure(figsize=(9, 7))
    sc = plt.scatter(
        pcx,
        pcy,
        c=vals,
        s=60,
        alpha=0.9,
        cmap="viridis",
    )
    cbar = plt.colorbar(sc)
    cbar.set_label(metric)

    plt.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
    plt.axvline(0, color="gray", linewidth=0.5, alpha=0.5)
    plt.xlabel(f"PC{comp_x+1}")
    plt.ylabel(f"PC{comp_y+1}")
    plt.title(f"PC{comp_x+1} vs PC{comp_y+1} colored by {metric}")
    plt.grid(alpha=0.3)

    out_fname = f"workloads_pca_pc{comp_x+1}_pc{comp_y+1}_by_{metric}.png"
    out_path = os.path.join(FIG_DIR, out_fname)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[metric-plot] Saved PCA scatter colored by {metric} to {out_path}")

from sklearn.linear_model import LinearRegression  # put at top of file with other imports

def main():
    print("=" * 60)
    print("WORKLOAD SIGNATURE VISUALIZATION")
    print("=" * 60)

    df = load_signatures()

    df = merge_with_calibration(df)

    pca, scaler, feature_cols = load_pca_bundle()
    X_pca = compute_pca_embeddings(df, pca, scaler, feature_cols)

    print(f"Loaded {len(df)} signature rows")
    print("Models:", ", ".join(sorted(df["model_name"].unique())))

    plot_pca_scatter(df, X_pca, annotate_trials=False)
    plot_pca_scatter_pair(df, X_pca, 0, 2, annotate_trials=False)
    plot_pca_scatter_pair(df, X_pca, 1, 2, annotate_trials=False)
    plot_pca_scatter_3d(df, X_pca, annotate_trials=False)
    plot_pca_3d_colored_by_metric(df, X_pca, "mean_power")
    plot_pca_3d_colored_by_metric(df, X_pca, "duration_sec")
    plot_scores_bar(df)

    metrics_to_color = ["duration_sec", "mean_power", "mean_temp", "energy_j"]
    for metric in metrics_to_color:
        if metric in df.columns:
            plot_pca_scatter_colored_by_metric(df, X_pca, 0, 2, metric)

    print("Done")

if __name__ == "__main__":
    main()
