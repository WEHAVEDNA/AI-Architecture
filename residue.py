import pandas as pd
import numpy as np
import joblib

CALIB_CSV = "models/pc_trace_calibration.csv"
PC_MODEL_PATH = "models/pc_to_thermal_power.pkl"

def compute_pc_residuals():
    calib = pd.read_csv(CALIB_CSV)

    bundle = joblib.load(PC_MODEL_PATH)
    models = bundle["models"]
    target_cols = bundle["target_cols"]

    preds = []
    for _, row in calib.iterrows():
        X = np.array([[row["pc1"], row["pc2"], row["pc3"]]])
        pred_row = {"trial_id": row["trial_id"]}
        for col in target_cols:
            pred_row[f"pred_{col}"] = float(models[col].predict(X)[0])
        preds.append(pred_row)

    preds_df = pd.DataFrame(preds)

    merged = calib.merge(preds_df, on="trial_id")

    for col in target_cols:
        merged[f"residual_{col}"] = merged[f"pred_{col}"] - merged[col]

    return merged

residual_df = compute_pc_residuals()
residual_df.to_csv("models/pc_vs_trace_residuals.csv", index=False)
print("wrote pc_vs_trace_residuals.csv")


