import os
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor  
TRACE_ROOT = "traces"
MAX_TRIAL_INDEX = 16

SIGNATURE_CSV = "signatures/all_signatures.csv"
PCA_MODEL_PATH = "models/pca_embedding.pkl"
CALIB_CSV = "models/pc_trace_calibration.csv"

PC_SPACE_MODEL_PATH = "models/pc_to_thermal_power.pkl"
PC_SPACE_GRID_CSV = "models/pc_thermal_power_grid.csv"
PC_TRACE_EVAL_CSV = "models/pc_trace_eval.csv"

PC_SPACE_TARGET_COLS = [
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


def load_pca_bundle(path=PCA_MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"PCA bundle not found at {path}")
    bundle = joblib.load(path)
    return bundle["pca"], bundle["scaler"], bundle["feature_cols"]


def build_trialid_to_pcs(df_sigs, pca, scaler, feature_cols):
    df = df_sigs.copy()

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    pcs_map = {}
    trial_ids = df["trial_id"].astype(str).tolist()
    for idx, tid in enumerate(trial_ids):
        pcs_map[tid] = X_pca[idx]

    return pcs_map


def extract_trace_features(trace_df):
    df = trace_df.copy()

    if "kernel_time_ms" in df.columns:
        df["kernel_time_ms"] = pd.to_numeric(
            df["kernel_time_ms"], errors="coerce"
        ).fillna(0.0)
    else:
        df["kernel_time_ms"] = 0.0

    mean_sm_util = df["sm_util"].mean()
    p95_sm_util = df["sm_util"].quantile(0.95)
    mean_mem_util = df["mem_util"].mean()

    mean_power = df["power"].mean()
    p95_power = df["power"].quantile(0.95)

    mean_temp = df["temp"].mean()
    max_temp = df["temp"].max()

    sm_clock_avg = df["sm_clock_mhz"].mean() if "sm_clock_mhz" in df.columns else np.nan
    mem_clock_avg = df["mem_clock_mhz"].mean() if "mem_clock_mhz" in df.columns else np.nan

    duration_sec_trace = df["timestamp"].max() - df["timestamp"].min()
    energy_j = mean_power * duration_sec_trace

    return {
        "mean_sm_util": mean_sm_util,
        "p95_sm_util": p95_sm_util,
        "mean_mem_util": mean_mem_util,
        "mean_power": mean_power,
        "p95_power": p95_power,
        "mean_temp": mean_temp,
        "max_temp": max_temp,
        "sm_clock_avg": sm_clock_avg,
        "mem_clock_avg": mem_clock_avg,
        "duration_sec_trace": duration_sec_trace,
        "energy_j": energy_j,
    }


def fit_rc_from_trace(trace_df, T_ambient=25.0,
                      min_dt=1e-3,
                      max_dt=None,
                      max_rel_rmse=0.5):

    if not all(col in trace_df.columns for col in ["temp", "power", "timestamp"]):
        return np.nan, np.nan

    df = trace_df[["timestamp", "temp", "power"]].copy()

    mask_finite = np.isfinite(df["timestamp"]) & np.isfinite(df["temp"]) & np.isfinite(df["power"])
    df = df[mask_finite]
    if len(df) < 3:
        return np.nan, np.nan

    df = df.sort_values("timestamp")
    t = df["timestamp"].values.astype(float)
    T = df["temp"].values.astype(float)
    P = df["power"].values.astype(float)

    dt = np.diff(t)
    dT = np.diff(T)
    T_mid = (T[:-1] + T[1:]) / 2.0
    P_mid = P[:-1]  

    valid = dt > min_dt
    if max_dt is not None:
        valid &= (dt <= max_dt)

    if not np.any(valid):
        return np.nan, np.nan

    dt = dt[valid]
    dT = dT[valid]
    T_mid = T_mid[valid]
    P_mid = P_mid[valid]

    b = dT / dt
    A = np.column_stack([
        P_mid,
        -(T_mid - T_ambient),
    ])

    try:
        x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        inv_C, inv_R_C = x
    except Exception:
        return np.nan, np.nan

    if inv_C <= 0 or inv_R_C <= 0 or not np.isfinite(inv_C) or not np.isfinite(inv_R_C):
        return np.nan, np.nan

    b_pred = A @ x
    rmse = np.sqrt(np.mean((b_pred - b) ** 2))
    denom = np.mean(np.abs(b)) + 1e-6
    rel_rmse = rmse / denom
    if rel_rmse > max_rel_rmse:
        return np.nan, np.nan

    C_th = 1.0 / inv_C
    R_th = C_th * (1.0 / inv_R_C)

    if not (np.isfinite(R_th) and np.isfinite(C_th)):
        return np.nan, np.nan

    return float(R_th), float(C_th)



def fit_power_model_from_trace(trace_df,
                               idle_util_thresh=10.0,
                               high_util_thresh=70.0,
                               mid_util_low=30.0,
                               mid_util_high=70.0):


    if "sm_util" not in trace_df.columns or "power" not in trace_df.columns:
        return {"P_idle": np.nan, "alpha": np.nan, "beta": np.nan}

    df = trace_df.copy()

    if "phase" in df.columns:
        busy_mask = df["phase"].isin(["forward", "backward", "optimizer"])
        if busy_mask.any():
            df = df[busy_mask]

    if len(df) == 0:
        return {"P_idle": np.nan, "alpha": np.nan, "beta": np.nan}

    u = df["sm_util"].astype(float).values / 100.0
    p = df["power"].astype(float).values

    idle_mask = (df["sm_util"] <= idle_util_thresh)
    if idle_mask.sum() >= 10:
        P_idle = float(np.median(p[idle_mask]))
    else:
        P_idle = float(np.percentile(p, 5))

    if not np.isfinite(P_idle):
        P_idle = float(np.median(p))

    high_mask = (df["sm_util"] >= high_util_thresh)
    if high_mask.sum() >= 10:
        u_high = u[high_mask]
        p_high = p[high_mask]
        u_high_mean = float(np.mean(u_high))
        P_high_mean = float(np.mean(p_high))
    else:
        k = max(10, int(0.2 * len(df)))
        idx_sorted = np.argsort(u)[-k:]
        u_high = u[idx_sorted]
        p_high = p[idx_sorted]
        u_high_mean = float(np.mean(u_high))
        P_high_mean = float(np.mean(p_high))

    delta_P = max(P_high_mean - P_idle, 0.0)
    u_high_mean = max(u_high_mean, 0.1) 

    alpha = delta_P / u_high_mean

    mid_mask = (df["sm_util"] >= mid_util_low) & (df["sm_util"] <= mid_util_high)
    beta = 1.0

    if mid_mask.sum() >= 20:
        u_mid = u[mid_mask]
        p_mid = p[mid_mask]
        u_mid_mean = float(np.mean(u_mid))
        P_mid_mean = float(np.mean(p_mid))

        num = max(P_mid_mean - P_idle, 1e-6)
        den = max(P_high_mean - P_idle, 1e-6)
        ratio_power = np.clip(num / den, 1e-6, 1.0 - 1e-6)

        ratio_u = np.clip(u_mid_mean / u_high_mean, 1e-3, 1.0 - 1e-6)

        beta_raw = np.log(ratio_power) / np.log(ratio_u)
        if np.isfinite(beta_raw):
            beta = float(np.clip(beta_raw, 0.5, 3.0))

    if not np.isfinite(alpha) or alpha < 0:
        alpha = float(np.median(p) - P_idle)
        alpha = max(alpha, 0.0)

    return {
        "P_idle": float(P_idle),
        "alpha": float(alpha),
        "beta": float(beta),
    }


from sklearn.ensemble import HistGradientBoostingRegressor


def train_pc_space_model(
    calib_df,
    target_cols=PC_SPACE_TARGET_COLS,
    learning_rate=0.05,
    max_depth=3,
    max_iter=300,
    min_samples_per_target=5,
    random_state=0,
):
    pc_cols = [c for c in calib_df.columns if c.startswith("pc")]
    pc_cols = sorted(pc_cols, key=lambda x: int(x[2:]))

    if len(pc_cols) == 0:
        print("[pc-space] No PC columns found in calib_df!")
        return None

    base_pc = calib_df[pc_cols].dropna()
    if base_pc.shape[0] < min_samples_per_target:
        print(f"[pc-space] Not enough PC points overall: {base_pc.shape[0]}")
        return None

    models = {}
    used_targets = []

    for col in target_cols:
        if col not in calib_df.columns:
            print(f"[pc-space] Skip '{col}': column not present in calib_df.")
            continue

        df_col = calib_df[pc_cols + [col]].dropna()
        n = df_col.shape[0]
        if n < min_samples_per_target:
            print(f"[pc-space] Skip '{col}': only {n} valid samples.")
            continue

        X = df_col[pc_cols].values
        y = df_col[col].values

        gb = HistGradientBoostingRegressor(
            learning_rate=learning_rate,
            max_depth=max_depth,
            max_iter=max_iter,
            random_state=random_state,
        )
        gb.fit(X, y)
        models[col] = gb
        used_targets.append(col)
        print(f"[pc-space] Trained GB for target '{col}' on {n} samples.")

    if not models:
        print("[pc-space] No targets had enough valid data to train.")
        return None

    pc_bounds = {}
    for name in pc_cols[:3]:
        pc_bounds[name] = (
            float(base_pc[name].min()),
            float(base_pc[name].max()),
        )

    bundle = {
        "models": models,
        "target_cols": used_targets,
        "pc_cols": pc_cols,
        "pc_bounds": pc_bounds,
    }

    os.makedirs(os.path.dirname(PC_SPACE_MODEL_PATH), exist_ok=True)
    joblib.dump(bundle, PC_SPACE_MODEL_PATH)
    print(
        f"[pc-space] Saved PC → thermal/power GB model "
        f"(targets={used_targets}, pc_cols={pc_cols}) to {PC_SPACE_MODEL_PATH}"
    )

    return bundle


def sample_pc_space_grid(pc_bundle, n_per_axis=21):
    if pc_bundle is None:
        return None

    models = pc_bundle["models"]
    target_cols = pc_bundle["target_cols"]
    pc_cols = pc_bundle.get("pc_cols", ["pc1", "pc2", "pc3"])
    bounds = pc_bundle["pc_bounds"]

    grid_axes = pc_cols[:3]
    pc_vals = {
        name: np.linspace(bounds[name][0], bounds[name][1], n_per_axis)
        for name in grid_axes
    }

    pc_grids = np.meshgrid(
        *[pc_vals[name] for name in grid_axes], indexing="ij"
    )

    flat = {name: g.ravel() for name, g in zip(grid_axes, pc_grids)}
    n_points = len(next(iter(flat.values())))

    data = {}
    for name in pc_cols:
        if name in flat:
            data[name] = flat[name]
        else:
            data[name] = np.zeros(n_points, dtype=float)

    X_grid = np.column_stack([data[name] for name in pc_cols])

    out = {name: data[name] for name in pc_cols}

    for col in target_cols:
        model = models[col]
        out[col] = model.predict(X_grid).astype(float)

    grid_df = pd.DataFrame(out)
    return grid_df


def evaluate_pc_model(calib_df, pc_bundle):
    if pc_bundle is None:
        print("[eval] No PC-space bundle, skipping evaluation.")
        return

    models = pc_bundle["models"]
    target_cols = pc_bundle["target_cols"]
    pc_cols = pc_bundle.get("pc_cols", ["pc1", "pc2", "pc3"])

    df = calib_df.copy()

    valid_mask = ~df[pc_cols].isna().any(axis=1)
    X_valid = df.loc[valid_mask, pc_cols].values

    for col in target_cols:
        if col not in df.columns:
            continue

        model = models[col]
        preds = np.full(len(df), np.nan, dtype=float)

        if X_valid.shape[0] > 0:
            preds_valid = model.predict(X_valid).astype(float)
            preds[valid_mask.values] = preds_valid

        df[f"pred_{col}"] = preds
        df[f"residual_{col}"] = df[f"pred_{col}"] - df[col]

    for col in target_cols:
        if col not in df.columns:
            continue
        mean_val = df[col].mean(skipna=True)
        df[f"trace_deviation_{col}"] = df[col] - mean_val

    os.makedirs(os.path.dirname(PC_TRACE_EVAL_CSV), exist_ok=True)
    df.to_csv(PC_TRACE_EVAL_CSV, index=False)
    print(
        f"[eval] Saved PC-space evaluation with residuals and deviations "
        f"to {PC_TRACE_EVAL_CSV}"
    )


# -------- NEW: axis report helper --------
def report_pc_axis_correlations(
    calib_df,
    target_cols=PC_SPACE_TARGET_COLS,
    max_pc=4,
):
    """Print corr(PCk, target) so you can see what each axis is aligned with."""
    pc_cols = [c for c in calib_df.columns if c.startswith("pc")]
    if not pc_cols:
        print("\n[axis-report] No PC columns in calibration dataframe; skipping.")
        return

    pc_cols = sorted(pc_cols, key=lambda x: int(x[2:]))
    pc_cols = pc_cols[:max_pc]

    print("\n" + "=" * 60)
    print("PC AXIS CORRELATION REPORT (using calibration table)")
    print("=" * 60)

    for pc in pc_cols:
        x = calib_df[pc].values.astype(float)
        print(f"\n  {pc}:")
        for tgt in target_cols:
            if tgt not in calib_df.columns:
                continue
            y = calib_df[tgt].values.astype(float)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 3:
                continue
            corr = np.corrcoef(x[mask], y[mask])[0, 1]
            print(f"    corr({pc}, {tgt:>10}) = {corr:+.3f}")
    print()


def main():
    print("=" * 60)
    print("BUILD PC→TRACE CALIBRATION TABLE + PC-SPACE MAP")
    print("=" * 60)
    print(f"TRACE_ROOT       = {TRACE_ROOT}")
    print(f"MAX_TRIAL_INDEX  = {MAX_TRIAL_INDEX}")
    print()

    if not os.path.exists(SIGNATURE_CSV):
        raise FileNotFoundError(f"{SIGNATURE_CSV} not found")

    df_sigs = pd.read_csv(SIGNATURE_CSV)
    if "trial_id" not in df_sigs.columns:
        raise RuntimeError("signatures CSV must contain 'trial_id' column.")

    pca, scaler, feature_cols = load_pca_bundle()
    trialid_to_pcs = build_trialid_to_pcs(df_sigs, pca, scaler, feature_cols)

    sig_by_trial = {tid: row for tid, row in df_sigs.set_index("trial_id").iterrows()}

    calib_rows = []
    total_traces = 0

    for trial_idx in range(1, MAX_TRIAL_INDEX + 1):
        run_id = str(trial_idx)
        run_folder = os.path.join(TRACE_ROOT, run_id)
        if not os.path.isdir(run_folder):
            continue

        print(f"\nScanning run folder: {run_folder}")
        files = os.listdir(run_folder)

        for fname in files:
            if not fname.endswith("_trace.csv"):
                continue
            if fname.endswith("_kernels.csv"):
                continue

            model_key = fname.replace("_trace.csv", "")
            trace_path = os.path.join(run_folder, fname)

            trial_id = f"{run_id}_{model_key}"
            if trial_id not in trialid_to_pcs:
                print(f"  [skip] trial_id={trial_id} not found in signatures.")
                continue

            if not os.path.exists(trace_path):
                print(f"  [skip] missing trace {trace_path}")
                continue

            sig_row = sig_by_trial.get(trial_id)
            if sig_row is None:
                print(f"    no signature row for trial_id={trial_id}")
                continue

            model_name = sig_row.get("model_name", "")
            duration_sec_sig = float(sig_row.get("duration_sec", np.nan))

            total_traces += 1
            print(f"  [use] trial_id={trial_id}, model={model_name}, trace={fname}")

            coords = trialid_to_pcs[trial_id]
            pc_cols = {f"pc{i+1}": float(v) for i, v in enumerate(coords)}

            trace_df = pd.read_csv(trace_path)

            trace_feats = extract_trace_features(trace_df)
            R_th, C_th = fit_rc_from_trace(trace_df)
            trace_feats["R_th"] = R_th
            trace_feats["C_th"] = C_th

            power_params = fit_power_model_from_trace(trace_df)
            trace_feats.update(power_params)

            calib_row = {
                "trial_id": trial_id,
                "run_id": run_id,
                "model_key": model_key,
                "model_name": model_name,
                "duration_sec": duration_sec_sig,
            }
            calib_row.update(pc_cols)
            calib_row.update(trace_feats)

            calib_rows.append(calib_row)

    if not calib_rows:
        print("\nNo calibration rows built")
        return

    calib_df_new = pd.DataFrame(calib_rows)

    os.makedirs(os.path.dirname(CALIB_CSV), exist_ok=True)
    if os.path.exists(CALIB_CSV):
        existing = pd.read_csv(CALIB_CSV)
        new_ids = set(calib_df_new["trial_id"].astype(str).tolist())
        existing = existing[~existing["trial_id"].astype(str).isin(new_ids)]
        calib_df_all = pd.concat([existing, calib_df_new], ignore_index=True)
    else:
        calib_df_all = calib_df_new

    calib_df_all.to_csv(CALIB_CSV, index=False)

    print("\n" + "-" * 60)
    print(f"Processed trace files : {total_traces}")
    print(f"Calibration rows built: {len(calib_rows)}")
    print(f"Total rows in {CALIB_CSV}: {len(calib_df_all)}")
    print("-" * 60)

    report_pc_axis_correlations(calib_df_all)

    print("\n" + "=" * 60)
    print("TRAIN PC THERMAL/POWER MODEL & SAMPLE PC SPACE GRID")
    print("=" * 60)

    pc_bundle = train_pc_space_model(calib_df_all)

    evaluate_pc_model(calib_df_all, pc_bundle)

    if pc_bundle is not None:
        grid_df = sample_pc_space_grid(pc_bundle, n_per_axis=21)
        if grid_df is not None:
            grid_df.to_csv(PC_SPACE_GRID_CSV, index=False)
            print(f"[pc-space] Saved PC-space grid with predictions to {PC_SPACE_GRID_CSV}")
        else:
            print("[pc-space] Grid generation skipped (no bundle).")
    else:
        print("[pc-space] Model training skipped.")


if __name__ == "__main__":
    main()
