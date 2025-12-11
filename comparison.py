#!/usr/bin/env python
"""
pc_space_predict_eval.py

Standalone script to:
  - Load pc_trace_calibration.csv (which has pc1, pc2, ... and true thermal/power fields)
  - Load pc_to_thermal_power.pkl (HistGradientBoostingRegressor models per target)
  - Predict each target from the PC coordinates
  - Compare predictions vs ground truth and print accuracy metrics:
        * n_samples
        * mean(y_true), mean(y_pred)
        * MAE
        * RMSE
        * R^2
        * MAPE (if meaningful)
  - Optionally save a CSV with predictions and residuals.

Assumes you've already run the calibration/training script that produced:
  - models/pc_trace_calibration.csv
  - models/pc_to_thermal_power.pkl
"""

import os
import numpy as np
import pandas as pd
import joblib


CALIB_CSV           = "models/pc_trace_calibration.csv"
PC_SPACE_MODEL_PATH = "models/pc_to_thermal_power.pkl"
EVAL_OUT_CSV        = "models/pc_trace_eval_metrics.csv"
SUMMARY_TXT         = "models/pc_trace_eval_summary.txt"  

TARGET_COLS = [
    "mean_power",
    "p95_power",
    "mean_temp",
    "max_temp",
    "energy_j",
    "P_idle",
    "alpha",
    "beta",
    "duration_sec",
]


def load_calibration(path=CALIB_CSV):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Calibration CSV not found at {path}")
    df = pd.read_csv(path)
    return df


def load_pc_space_bundle(path=PC_SPACE_MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"PC-space model not found at {path}")
    bundle = joblib.load(path)
    # expected keys: "models", "target_cols", "pc_cols", "pc_bounds"
    return bundle


def compute_metrics(y_true, y_pred):
    n = len(y_true)
    if n == 0:
        return None

    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    y_mean = float(np.mean(y_true))

    # R^2
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    if ss_tot > 0:
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = np.nan

    nonzero_mask = np.abs(y_true) > 1e-8
    if np.any(nonzero_mask):
        mape = float(np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) /
                                    y_true[nonzero_mask])) * 100.0)
    else:
        mape = np.nan

    return {
        "n": n,
        "y_true_mean": y_mean,
        "y_pred_mean": float(np.mean(y_pred)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape_pct": mape,
    }


def evaluate_pc_space_model(calib_df, pc_bundle, targets=TARGET_COLS,
                            save_per_row_csv=True, csv_path=EVAL_OUT_CSV,
                            save_summary_txt=True, summary_path=SUMMARY_TXT):
    models = pc_bundle["models"]
    pc_cols = pc_bundle["pc_cols"]  # e.g. ["pc1","pc2","pc3",...]

    if not all(col in calib_df.columns for col in pc_cols):
        missing = [c for c in pc_cols if c not in calib_df.columns]
        raise RuntimeError(f"Calibration CSV missing PC columns: {missing}")

    X = calib_df[pc_cols].values
    X = np.asarray(X, dtype=float)

    # Prepare columns for preds and residuals
    df_eval = calib_df.copy()
    metrics_by_target = {}

    lines_summary = []
    lines_summary.append("=" * 60)
    lines_summary.append("PC-SPACE MODEL EVALUATION (prediction vs ground truth)")
    lines_summary.append("=" * 60)

    for tgt in targets:
        if tgt not in models:
            lines_summary.append(f"\n[tgt={tgt}] No trained model found in bundle; skipping.")
            metrics_by_target[tgt] = None
            continue
        if tgt not in df_eval.columns:
            lines_summary.append(f"\n[tgt={tgt}] No ground-truth column in calibration CSV; skipping.")
            metrics_by_target[tgt] = None
            continue

        model = models[tgt]
        try:
            y_pred_all = model.predict(X).astype(float)
        except Exception as e:
            lines_summary.append(f"\n[tgt={tgt}] Prediction failed: {e}")
            metrics_by_target[tgt] = None
            continue

        col_true = df_eval[tgt].values.astype(float)
        df_eval[f"pred_{tgt}"] = y_pred_all
        df_eval[f"residual_{tgt}"] = y_pred_all - col_true

        mask = ~np.isnan(col_true) & ~np.isnan(y_pred_all)
        y_true = col_true[mask]
        y_pred = y_pred_all[mask]

        metrics = compute_metrics(y_true, y_pred)
        metrics_by_target[tgt] = metrics

        if metrics is None:
            lines_summary.append(f"\n[tgt={tgt}] Not enough valid samples to compute metrics.")
            continue

        lines_summary.append(f"\n[tgt={tgt}]")
        lines_summary.append(f"  n_samples       : {metrics['n']}")
        lines_summary.append(f"  mean(y_true)    : {metrics['y_true_mean']:.3f}")
        lines_summary.append(f"  mean(y_pred)    : {metrics['y_pred_mean']:.3f}")
        lines_summary.append(f"  MAE             : {metrics['mae']:.3f}")
        lines_summary.append(f"  RMSE            : {metrics['rmse']:.3f}")
        lines_summary.append(f"  R^2             : {metrics['r2']:.3f}" if not np.isnan(metrics['r2']) else "  R^2             : nan")
        if not np.isnan(metrics["mape_pct"]):
            lines_summary.append(f"  MAPE            : {metrics['mape_pct']:.2f}%")
        else:
            lines_summary.append("  MAPE            : nan (no non-zero ground truth)")

    # Save per-row eval CSV
    if save_per_row_csv:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df_eval.to_csv(csv_path, index=False)
        lines_summary.append("\nPer-row predictions + residuals saved to:")
        lines_summary.append(f"  {csv_path}")

    # Print and optionally save summary
    summary_text = "\n".join(lines_summary)
    print("\n" + summary_text)

    if save_summary_txt:
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        with open(summary_path, "w") as f:
            f.write(summary_text)
        print(f"\nSummary metrics saved to:\n  {summary_path}")

    return metrics_by_target, df_eval


def main():
    print("=" * 60)
    print("PC-SPACE THERMAL/POWER PREDICTION + ACCURACY EVALUATION")
    print("=" * 60)

    print(f"Loading calibration from {CALIB_CSV} ...")
    calib_df = load_calibration()

    print(f"Loading PC-space model from {PC_SPACE_MODEL_PATH} ...")
    pc_bundle = load_pc_space_bundle()

    metrics_by_tgt, df_eval = evaluate_pc_space_model(
        calib_df,
        pc_bundle,
        targets=TARGET_COLS,
        save_per_row_csv=True,
        csv_path=EVAL_OUT_CSV,
        save_summary_txt=True,
        summary_path=SUMMARY_TXT,
    )

    print("\nDone.\n")


if __name__ == "__main__":
    main()
