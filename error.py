import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

PC_TRACE_EVAL_CSV = "models/pc_trace_eval.csv"

METRICS = [
    "mean_temp",
    "mean_power",
    "p95_power",
    "max_temp",
    "energy_j",
    "duration_sec",
]

def compute_metrics(df, metric):
    actual = df[metric].values
    pred = df[f"pred_{metric}"].values
    
    mask = ~(np.isnan(actual) | np.isnan(pred))
    actual = actual[mask]
    pred = pred[mask]

    if len(actual) == 0:
        return None

    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae  = mean_absolute_error(actual, pred)
    r2   = r2_score(actual, pred)

    baseline_pred = np.full_like(actual, actual.mean())
    rmse_base = np.sqrt(mean_squared_error(actual, baseline_pred))
    r2_base   = r2_score(actual, baseline_pred)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "RMSE_baseline": rmse_base,
    }


def main():
    df = pd.read_csv(PC_TRACE_EVAL_CSV)
    print(f"Loaded {len(df)} rows")

    print("\n=== MODEL ERROR METRICS ===")
    
    for metric in METRICS:
        pred_col = f"pred_{metric}"
        if pred_col not in df.columns:
            continue

        stats = compute_metrics(df, metric)
        if stats is None:
            print(f"{metric}: insufficient data")
            continue

        print(f"\n--- {metric} ---")
        print(f"RMSE           : {stats['RMSE']:.4f}")
        print(f"MAE            : {stats['MAE']:.4f}")
        print(f"R2             : {stats['R2']:.4f}")
        print(f"Baseline RMSE  : {stats['RMSE_baseline']:.4f}")

        if stats['RMSE'] < stats['RMSE_baseline']:
            print("Model beats baseline")
        else:
            print("Model does NOT beat baselin")


if __name__ == "__main__":
    main()
