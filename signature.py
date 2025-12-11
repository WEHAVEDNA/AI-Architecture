import os
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

from scipy import stats
import joblib


def compute_distribution_features(series, name_prefix):
    values = series.values.astype(float)

    if len(values) < 2:
        return {}

    # normalize for trend
    values_norm = (values - np.min(values)) / (np.max(values) - np.min(values) + 1e-9)

    features = {}

    features[f"{name_prefix}_p50"] = float(np.percentile(values, 50))
    features[f"{name_prefix}_p90"] = float(np.percentile(values, 90))
    features[f"{name_prefix}_p99"] = float(np.percentile(values, 99))
    features[f"{name_prefix}_iqr"] = float(
        np.percentile(values, 75) - np.percentile(values, 25)
    )

    features[f"{name_prefix}_cv"] = float(
        np.std(values) / (np.mean(values) + 1e-9)
    )

    features[f"{name_prefix}_skew"] = float(stats.skew(values))
    features[f"{name_prefix}_kurtosis"] = float(stats.kurtosis(values))

    if len(values) > 1:
        acf = np.corrcoef(values[:-1], values[1:])[0, 1]
        features[f"{name_prefix}_acf1"] = float(acf if not np.isnan(acf) else 0.0)

    if len(values) > 2:
        x = np.arange(len(values))
        slope, _ = np.polyfit(x, values_norm, 1)
        features[f"{name_prefix}_trend"] = float(slope)

    return features


def compute_utilization_shape_features(u, prefix):
    u = np.asarray(u, dtype=float)
    n = len(u)
    features = {}

    if n < 3:
        return features

    u_min, u_max = np.min(u), np.max(u)
    u_norm = (u - u_min) / (u_max - u_min + 1e-9)

    du = np.diff(u_norm)
    if len(du) > 0:
        features[f"{prefix}_slope_mean"] = float(np.mean(du))
        features[f"{prefix}_slope_std"] = float(np.std(du))
        features[f"{prefix}_slope_abs_mean"] = float(np.mean(np.abs(du)))
        features[f"{prefix}_slope_cv"] = float(
            np.std(du) / (np.mean(np.abs(du)) + 1e-6)
        )

        signs = np.sign(du)
        sign_changes = np.sum(signs[1:] * signs[:-1] < 0)
        features[f"{prefix}_slope_sign_changes"] = float(sign_changes)
        features[f"{prefix}_slope_sign_change_rate"] = float(
            sign_changes / max(1, len(du) - 1)
        )

    states = np.zeros(n, dtype=int)
    states[u_norm > 0.7] = 2
    mid_mask = (u_norm >= 0.3) & (u_norm <= 0.7)
    states[mid_mask] = 1

    transitions = np.sum(states[1:] != states[:-1])
    features[f"{prefix}_state_transitions"] = float(transitions)
    features[f"{prefix}_state_transition_rate"] = float(
        transitions / max(1, n - 1)
    )

    high = states == 2
    run_lengths = []
    current = 0
    for v in high:
        if v:
            current += 1
        elif current > 0:
            run_lengths.append(current)
            current = 0
    if current > 0:
        run_lengths.append(current)

    if run_lengths:
        run_lengths = np.asarray(run_lengths, dtype=float)
        features[f"{prefix}_high_run_count"] = float(len(run_lengths))
        features[f"{prefix}_high_run_mean"] = float(np.mean(run_lengths))
        features[f"{prefix}_high_run_std"] = float(np.std(run_lengths))
        features[f"{prefix}_high_run_max"] = float(np.max(run_lengths))
        features[f"{prefix}_high_run_density"] = float(len(run_lengths) / n)
    else:
        features[f"{prefix}_high_run_count"] = 0.0
        features[f"{prefix}_high_run_density"] = 0.0

    u_mean = np.mean(u_norm)
    u_std = np.std(u_norm)
    if (u_mean + u_std) > 0:
        burstiness = (u_std - u_mean) / (u_std + u_mean + 1e-9)
    else:
        burstiness = 0.0
    features[f"{prefix}_burstiness"] = float(burstiness)

    u_centered = u_norm - np.mean(u_norm)
    spectrum = np.fft.rfft(u_centered)
    power_spec = np.abs(spectrum) ** 2

    if len(power_spec) > 1:
        freqs = np.fft.rfftfreq(n)
        total_power = power_spec[1:].sum()
        if total_power > 0:
            centroid = (freqs[1:] * power_spec[1:]).sum() / total_power
            features[f"{prefix}_spec_centroid"] = float(centroid)

            low_mask = freqs[1:] <= 0.1
            low_power = power_spec[1:][low_mask].sum()
            features[f"{prefix}_spec_lowfrac"] = float(low_power / total_power)
        else:
            features[f"{prefix}_spec_centroid"] = 0.0
            features[f"{prefix}_spec_lowfrac"] = 0.0

    return features


def compute_phase_invariant_features(df):
    features = {}

    if len(df) == 0:
        return features

    if "phase" in df.columns:
        busy_phases = ["forward", "backward", "optimizer"]
        busy_mask = df["phase"].isin(busy_phases)
        idle_mask = ~busy_mask

        features["idle_fraction"] = float(np.mean(idle_mask))

        if busy_mask.any():
            df_busy = df[busy_mask].copy()
        else:
            df_busy = df.copy()
    else:
        df_busy = df

    sm_util = df_busy["sm_util"].values / 100.0  # -> [0,1]
    mem_util = df_busy["mem_util"].values / 100.0

    features.update(
        compute_distribution_features(pd.Series(sm_util * 100), "sm_util")
    )
    features.update(
        compute_distribution_features(pd.Series(mem_util * 100), "mem_util")
    )

    features.update(
        compute_utilization_shape_features(sm_util, "sm_util_shape")
    )
    features.update(
        compute_utilization_shape_features(mem_util, "mem_util_shape")
    )

    sm_mean = np.mean(sm_util)
    mem_mean = np.mean(mem_util)

    features["sm_mem_ratio"] = float(sm_mean / (mem_mean + 1e-6))

    if len(sm_util) > 1:
        corr = np.corrcoef(sm_util, mem_util)[0, 1]
        features["sm_mem_correlation"] = float(corr if not np.isnan(corr) else 0.0)
    else:
        features["sm_mem_correlation"] = 0.0

    features["high_util_fraction"] = float(np.mean(sm_util > 0.7))
    features["low_util_fraction"] = float(np.mean(sm_util < 0.3))
    features["mid_util_fraction"] = float(
        np.mean((sm_util >= 0.3) & (sm_util <= 0.7))
    )

    features["sm_util_cv"] = float(np.std(sm_util) / (np.mean(sm_util) + 1e-6))
    features["mem_util_cv"] = float(np.std(mem_util) / (np.mean(mem_util) + 1e-6))

    if "mem_used_mb" in df_busy.columns:
        mem_used = df_busy["mem_used_mb"].values
        features["mem_usage_mean"] = float(np.mean(mem_used))
        features["mem_usage_std"] = float(np.std(mem_used))
        features["mem_usage_cv"] = float(
            np.std(mem_used) / (np.mean(mem_used) + 1e-6)
        )

    if "mem_clock_mhz" in df_busy.columns:
        mem_bw = mem_util * df_busy["mem_clock_mhz"].values
        if np.max(mem_bw) > 0:
            features["mem_bw_normalized"] = float(
                np.mean(mem_bw) / np.max(mem_bw)
            )

    if "sm_clock_mhz" in df_busy.columns:
        sm_clock = df_busy["sm_clock_mhz"].values
        features["sm_clock_cv"] = float(
            np.std(sm_clock) / (np.mean(sm_clock) + 1e-6)
        )
        if len(sm_clock) > 1:
            corr_sc = np.corrcoef(sm_clock, sm_util)[0, 1]
            features["sm_clock_util_corr"] = float(
                corr_sc if not np.isnan(corr_sc) else 0.0
            )
        else:
            features["sm_clock_util_corr"] = 0.0

    return features


def compute_kernel_invariant_features(kernel_file):

    if not os.path.exists(kernel_file):
        return {}

    df = pd.read_csv(kernel_file)

    if len(df) < 3 or "duration_ms" not in df.columns:
        return {}

    features = {}

    phases = ["forward", "backward", "optimizer"]
    phase_times = {}

    if "phase" in df.columns:
        for phase in phases:
            phase_data = df[df["phase"] == phase]["duration_ms"].values
            if len(phase_data) > 0:
                phase_times[phase] = phase_data

        if len(phase_times) == 3:
            total = sum(np.sum(times) for times in phase_times.values())
            if total > 0:
                features["fwd_fraction"] = float(
                    np.sum(phase_times["forward"]) / total
                )
                features["bwd_fraction"] = float(
                    np.sum(phase_times["backward"]) / total
                )
                features["opt_fraction"] = float(
                    np.sum(phase_times["optimizer"]) / total
                )

            fwd_mean = np.mean(phase_times["forward"])
            bwd_mean = np.mean(phase_times["backward"])

            if fwd_mean > 0:
                features["bwd_fwd_ratio"] = float(bwd_mean / fwd_mean)
                features["compute_bound_score"] = float(
                    np.clip(2.0 - (bwd_mean / fwd_mean - 2.0), 0, 1)
                )

        phase_seq = df["phase"].astype(str).values
        if len(phase_seq) > 1:
            trans = np.sum(phase_seq[1:] != phase_seq[:-1])
            features["phase_switch_count"] = float(trans)
            features["phase_switch_rate"] = float(
                trans / max(1, len(phase_seq) - 1)
            )

    dur = df["duration_ms"].values.astype(float)
    if len(dur) > 1:
        features["phase_duration_mean"] = float(np.mean(dur))
        features["phase_duration_cv"] = float(
            np.std(dur) / (np.mean(dur) + 1e-6)
        )

    features["kernel_count"] = float(len(df))
    if "kernel_name" in df.columns:
        features["unique_kernel_count"] = float(df["kernel_name"].nunique())
    else:
        features["unique_kernel_count"] = 0.0

    op_col = None
    for cand in ["op_type", "op_kind", "op", "category"]:
        if cand in df.columns:
            op_col = cand
            break

    if op_col is not None:
        op_series = df[op_col].astype(str).str.lower()
        total_time = float(df["duration_ms"].sum()) or 1.0

        def frac_contains(substrs):
            mask = False
            for s in substrs:
                mask = mask | op_series.str.contains(s)
            return float(df[mask]["duration_ms"].sum() / total_time)

        features["conv_time_fraction"] = frac_contains(
            ["conv", "convolution"]
        )
        features["gemm_time_fraction"] = frac_contains(
            ["gemm", "matmul", "mm", "sgemm", "dgemm"]
        )
        features["attn_time_fraction"] = frac_contains(
            ["attn", "attention"]
        )
    else:
        features["conv_time_fraction"] = 0.0
        features["gemm_time_fraction"] = 0.0
        features["attn_time_fraction"] = 0.0

    for phase, times in phase_times.items():
        if len(times) > 1:
            features[f"{phase}_cv"] = float(
                np.std(times) / (np.mean(times) + 1e-6)
            )
            features.update(
                compute_distribution_features(
                    pd.Series(times), f"{phase}_time"
                )
            )

    return features


def compute_tensor_core_likelihood(features):
    util_signals = []

    sm_p90 = features.get("sm_util_p90", None)       # 0..100
    u_mean = features.get("u_mean", None)            # 0..1
    u_duty_high = features.get("u_duty_high", None)  # 0..1
    sm_util_cv = features.get("sm_util_cv", None)    # ~0..1+

    if sm_p90 is not None:
        # good contrast: 50% -> 0, 90%+ -> ~1
        util_hot = (sm_p90 - 50.0) / 40.0
        util_signals.append(np.clip(util_hot, 0.0, 1.2))  # allow slight >1

    if u_mean is not None:
        # 0.2 -> 0, 0.8 -> 1
        util_mean = (u_mean - 0.2) / 0.6
        util_signals.append(np.clip(util_mean, 0.0, 1.2))

    if u_duty_high is not None:
        # directly use, but let >0.5 really stand out
        duty = u_duty_high * 1.5
        util_signals.append(np.clip(duty, 0.0, 1.5))

    if sm_util_cv is not None:
        # stability: CV ~ 0 -> 1, CV >= 1 -> 0
        stability = 1.0 - np.clip(sm_util_cv, 0.0, 1.0)
        util_signals.append(stability)

    util_block = np.mean(util_signals) if util_signals else 0.5

    shape_signals = []

    spec_lowfrac = features.get("sm_util_shape_spec_lowfrac", None)
    high_run_mean = features.get("sm_util_shape_high_run_mean", None)
    high_run_density = features.get("sm_util_shape_high_run_density", None)
    burstiness = features.get("sm_util_shape_burstiness", None)
    slope_sign_change_rate = features.get("sm_util_shape_slope_sign_change_rate", None)

    if spec_lowfrac is not None:
        s = (spec_lowfrac - 0.3) / 0.4   # 0.3 -> 0, 0.7 -> 1
        shape_signals.append(np.clip(s, 0.0, 1.5))

    if slope_sign_change_rate is not None:
        s = 1.0 - np.clip(slope_sign_change_rate / 0.5, 0.0, 1.0)
        shape_signals.append(s)

    if high_run_mean is not None:
        s = np.tanh(high_run_mean / 30.0)
        shape_signals.append(s)

    if high_run_density is not None:
        s = high_run_density * 3.0
        shape_signals.append(np.clip(s, 0.0, 1.5))

    if burstiness is not None:
        b = float(np.clip(burstiness, -1.0, 1.0))
        s = 1.0 - abs(b)
        shape_signals.append(s)

    shape_block = np.mean(shape_signals) if shape_signals else 0.5

    compute_signals = []

    compute_bound_score = features.get("compute_bound_score", None)
    bwd_fwd_ratio = features.get("bwd_fwd_ratio", None)

    if compute_bound_score is not None:
        compute_signals.append(np.clip(compute_bound_score, 0.0, 1.2))

    if bwd_fwd_ratio is not None and bwd_fwd_ratio > 0:
        symmetry = 1.0 - abs(bwd_fwd_ratio - 2.0) / 0.5
        compute_signals.append(np.clip(symmetry, 0.0, 1.2))

    compute_block = np.mean(compute_signals) if compute_signals else 0.5

    raw_score = (
        0.45 * util_block +
        0.45 * shape_block +
        0.10 * compute_block
    )

    u_mean = features.get("u_mean", None)
    if u_mean is not None:
        util_gate = (u_mean - 0.2) / 0.5
        util_gate = float(np.clip(util_gate, 0.0, 1.0))
    else:
        util_gate = 1.0

    gated = raw_score * util_gate

    x = np.clip(gated, 0.0, 1.5)
    k = 5.0
    x0 = 0.7
    prob = 1.0 / (1.0 + np.exp(-k * (x - x0)))

    return float(prob)


def compute_workload_signature(trace_file, kernel_file, model_name):
    print(f"\nProcessing {model_name}...")

    df = pd.read_csv(trace_file)
    if len(df) == 0:
        print(f"  Empty trace for {model_name}, skipping.")
        return None

    signature = {"model_name": model_name}
    signature["num_samples"] = int(len(df))
    signature["duration_sec"] = float(
        df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]
    )

    # Derive a trial_id compatible with the calibration script pattern:
    #   trial_id = "<run_id>_<model_key>"
    # where trace_file is like "traces/0/resnet_trace.csv"
    try:
        rel = os.path.relpath(trace_file, start="traces")
        parts = rel.split(os.sep)
        if len(parts) >= 2:
            run_id = parts[0]
            fname = parts[1]
            if fname.endswith("_trace.csv"):
                model_key = fname.replace("_trace.csv", "")
            else:
                model_key = os.path.splitext(fname)[0]
            trial_id = f"{run_id}_{model_key}"
        else:
            trial_id = model_name
    except Exception:
        trial_id = model_name
    signature["trial_id"] = trial_id

    phase_features = compute_phase_invariant_features(df)
    signature.update(phase_features)

    kernel_features = compute_kernel_invariant_features(kernel_file)
    signature.update(kernel_features)

    # utilization model features
    util_params = fit_utilization_model(trace_file)
    signature.update(util_params)

    signature["tensor_core_likelihood"] = compute_tensor_core_likelihood(
        signature
    )

    compute_score = 0.0
    memory_score = 0.0

    sm_p90 = signature.get("sm_util_p90", None)
    mem_p90 = signature.get("mem_util_p90", None)

    sm_shape_run = signature.get("sm_util_shape_high_run_density", 0.0)
    sm_shape_lowfreq = signature.get("sm_util_shape_spec_lowfrac", 0.0)
    mem_shape_run = signature.get("mem_util_shape_high_run_density", 0.0)

    mem_bw_norm = signature.get("mem_bw_normalized", 0.0)

    if sm_p90 is not None and mem_p90 is not None:
        sm_hi = np.clip((sm_p90 - 30.0) / 70.0, 0.0, 1.0)
        mem_hi = np.clip((mem_p90 - 30.0) / 70.0, 0.0, 1.0)

        sm_shape_factor = 0.5 * sm_shape_run + 0.5 * sm_shape_lowfreq
        sm_shape_factor = float(np.clip(sm_shape_factor, 0.0, 1.0))

        compute_raw = sm_hi * (1.0 - 0.7 * mem_hi)
        compute_raw *= (0.5 + 0.5 * sm_shape_factor)
        compute_score = float(np.clip(compute_raw, 0.0, 1.0))

        mem_shape_factor = float(np.clip(mem_shape_run, 0.0, 1.0))
        mem_bw_factor = float(np.clip(mem_bw_norm, 0.0, 1.0))

        memory_raw = mem_hi
        memory_raw *= (0.5 + 0.5 * mem_shape_factor)
        memory_raw *= (0.3 + 0.7 * mem_bw_factor)
        memory_score = float(np.clip(memory_raw, 0.0, 1.0))

    signature["compute_heavy_score"] = compute_score
    signature["memory_heavy_score"] = memory_score

    signature["balanced_score"] = float(
        1.0 - abs(compute_score - memory_score)
    )

    print(f"  extracted {len(signature)} features")
    print(f"    Trial ID:     {signature['trial_id']}")
    print(f"    Compute-heavy: {signature['compute_heavy_score']:.2f}")
    print(f"    Memory-heavy:  {signature['memory_heavy_score']:.2f}")
    print(f"    Tensor Core:   {signature['tensor_core_likelihood']:.2f}")

    return signature

def print_pca_axis_report(pca, feature_cols, top_k=8, out_csv="signatures/pca_axis_report.csv"):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    components = pca.components_  
    n_components, n_features = components.shape

    rows = []

    print("\n=== PCA AXIS REPORT ===")
    print(f"components: {n_components}, features: {n_features}\n")

    for comp_idx in range(n_components):
        comp = components[comp_idx]
        sorted_idx = np.argsort(np.abs(comp))[::-1]

        print(f"--- PC{comp_idx + 1} ---")
        print(f"Explained variance ratio: {pca.explained_variance_ratio_[comp_idx]:.3f}")
        print("Top loadings:")

        for rank in range(min(top_k, len(sorted_idx))):
            j = sorted_idx[rank]
            feat = feature_cols[j]
            weight = comp[j]
            rows.append({
                "pc": f"PC{comp_idx + 1}",
                "rank": rank + 1,
                "feature": feat,
                "loading": float(weight),
                "abs_loading": float(abs(weight)),
                "explained_variance_ratio": float(pca.explained_variance_ratio_[comp_idx]),
            })
            print(f"  {rank + 1:2d}. {feat:<35} loading={weight:+.4f}")

        print()

    df_report = pd.DataFrame(rows)
    df_report.to_csv(out_csv, index=False)
    print(f"PCA axis report saved to {out_csv}")


def apply_pca_embedding(signatures_df, n_components=8):

    canonical_cols = [
        # high-level characterization
        "compute_heavy_score",
        "memory_heavy_score",
        "balanced_score",
        "tensor_core_likelihood",

        # utilization level + distribution
        "sm_util_p90",
        "mem_util_p90",
        "high_util_fraction",
        "mid_util_fraction",
        "low_util_fraction",
        "sm_mem_ratio",
        "sm_mem_correlation",
        "sm_util_cv",
        "mem_util_cv",

        # temporal/utilization shape features
        "sm_util_shape_high_run_density",
        "sm_util_shape_spec_lowfrac",
        "sm_util_shape_burstiness",
        "sm_util_shape_slope_sign_change_rate",
        "mem_util_shape_high_run_density",
        "mem_util_shape_spec_lowfrac",
        "mem_util_shape_burstiness",

        # memory usage & clocks
        "mem_bw_normalized",
        "mem_usage_mean",
        "mem_usage_std",
        "mem_usage_cv",
        "sm_clock_cv",
        "sm_clock_util_corr",

        # phase timing (kernel side)
        "fwd_fraction",
        "bwd_fraction",
        "opt_fraction",
        "bwd_fwd_ratio",
        "compute_bound_score",

        # NEW: phase / kernel complexity
        "phase_switch_count",
        "phase_switch_rate",
        "phase_duration_mean",
        "phase_duration_cv",
        "kernel_count",
        "unique_kernel_count",

        # conv/gemm/attn fractions
        "conv_time_fraction",
        "gemm_time_fraction",
        "attn_time_fraction",

        # utilization model features
        "u_mean",
        "u_std",
        "u_acf1",
        "u_duty_high",

        # duration: included so PCA encodes how long workloads run
        "duration_sec",
    ]


    for col in canonical_cols:
        if col not in signatures_df.columns:
            signatures_df[col] = 0.0

    numeric_cols = [
        c for c in canonical_cols
        if pd.api.types.is_numeric_dtype(signatures_df[c])
    ]

    if len(numeric_cols) < 2:
        numeric_cols = signatures_df.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols if c not in ["num_samples"]]

    X = signatures_df[numeric_cols].values
    X = np.nan_to_num(X, nan=0.0)

    if X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError("Need at least 2 models and 2 features for PCA")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    max_allowed = min(X_scaled.shape[0], X_scaled.shape[1])
    n_components = min(n_components, max_allowed)

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    print("\nPCA Compression:")
    print(f"  Original dimensions: {X_scaled.shape[1]}")
    print(f"  Compressed to:       {n_components}")
    print(
        f"  Explained variance:  {np.sum(pca.explained_variance_ratio_):.2%}"
    )

    pca_df = pd.DataFrame(
        X_pca, columns=[f"pca_{i}" for i in range(n_components)]
    )

    return pca_df, pca, scaler, numeric_cols


def fit_utilization_model(trace_file):
    df = pd.read_csv(trace_file)
    if "sm_util" not in df.columns or len(df) == 0:
        return {"u_mean": 0.0, "u_std": 0.0, "u_acf1": 0.0, "u_duty_high": 0.0}

    if "phase" in df.columns:
        busy_mask = df["phase"].isin(["forward", "backward", "optimizer"])
        if busy_mask.any():
            df = df[busy_mask]

    u = df["sm_util"].values / 100.0

    u_mean = np.mean(u)
    u_std = np.std(u)

    if len(u) > 1:
        u_acf1 = np.corrcoef(u[:-1], u[1:])[0, 1]
        u_acf1 = u_acf1 if not np.isnan(u_acf1) else 0.0
    else:
        u_acf1 = 0.0

    u_duty_high = np.mean(u > 0.8)

    return {
        "u_mean": float(u_mean),
        "u_std": float(u_std),
        "u_acf1": float(u_acf1),
        "u_duty_high": float(u_duty_high),
    }


def fit_power_model(trace_file):  # not used currently
    df = pd.read_csv(trace_file)
    if "sm_util" not in df.columns or "power" not in df.columns or len(df) == 0:
        return {"P_idle": 0.0, "alpha": 0.0, "beta": 1.0}

    if "phase" in df.columns:
        busy_mask = df["phase"].isin(["forward", "backward", "optimizer"])
        if busy_mask.any():
            df = df[busy_mask]

    u = df["sm_util"].values / 100.0
    p = df["power"].values

    mask = u > 0.1
    u_fit = u[mask]
    p_fit = p[mask]

    if len(u_fit) < 2:
        u_fit = u
        p_fit = p

    X = np.column_stack([np.ones_like(u_fit), u_fit])
    try:
        coeffs, residuals, _, _ = np.linalg.lstsq(X, p_fit, rcond=None)
        P_idle, alpha = coeffs
    except Exception:
        P_idle = np.min(p)
        alpha = (np.max(p) - np.min(p))

    high_util_mask = u > 0.7
    if high_util_mask.sum() > 5:
        predicted_high = P_idle + alpha * u[high_util_mask]
        actual_high = p[high_util_mask]
        error_high = np.mean(actual_high - predicted_high)

        if error_high > 10:
            beta = 1.3
        elif error_high > 5:
            beta = 1.15
        else:
            beta = 1.0
    else:
        beta = 1.0

    return {
        "P_idle": float(P_idle),
        "alpha": float(alpha),
        "beta": float(beta),
    }


def main():
    print("=" * 60)
    print("SIGNATURE EXTRACTION")
    print("=" * 60)

    os.makedirs("signatures", exist_ok=True)

    models = {
        "ResNet": {
            "trace": "traces/0/resnet_trace.csv",
            "kernels": "traces/0/resnet_trace_kernels.csv",
        },
        "Transformer": {
            "trace": "traces/0/transformer_trace.csv",
            "kernels": "traces/0/transformer_trace_kernels.csv",
        },
        "MLP": {
            "trace": "traces/0/mlp_trace.csv",
            "kernels": "traces/0/mlp_trace_kernels.csv",
        },
        "LSTM": {
            "trace": "traces/0/lstm_trace.csv",
            "kernels": "traces/0/lstm_trace_kernels.csv",
        },
        "GNN": {
            "trace": "traces/0/gnn_trace.csv",
            "kernels": "traces/0/gnn_trace_kernels.csv",
        },
        "ViT": {
            "trace": "traces/0/vit_trace.csv",
            "kernels": "traces/0/vit_trace_kernels.csv",
        },
    }

    all_signatures = []

    for model_name, files in models.items():
        trace_file = files["trace"]
        kernel_file = files["kernels"]

        if not os.path.exists(trace_file):
            print(f"{trace_file} not found, skipping {model_name}")
            continue

        signature = compute_workload_signature(
            trace_file, kernel_file, model_name
        )
        if signature is None:
            continue

        # power_params = fit_power_model(trace_file)
        # signature.update(power_params)

        sig_file = f"signatures/{model_name.lower()}_signature.json"
        with open(sig_file, "w") as f:
            json.dump(signature, f, indent=2)

        print(f"  saved to {sig_file}")
        all_signatures.append(signature)

    if all_signatures:
        df = pd.DataFrame(all_signatures)
        df.to_csv("signatures/all_signatures.csv", index=False)

        if "tensor_core_likelihood" in df.columns:
            t = df["tensor_core_likelihood"].values
            t_min, t_max = float(np.min(t)), float(np.max(t))
            if t_max > t_min:
                df["tensor_core_likelihood_norm"] = (t - t_min) / (t_max - t_min)
            else:
                df["tensor_core_likelihood_norm"] = 0.5

        print("\n" + "=" * 60)
        print("SIGNATURE SUMMARY")
        print("=" * 60)
        print(f"features per model: {len(df.columns)}")

        key_features = [
            "trial_id",
            "model_name",
            "compute_heavy_score",
            "memory_heavy_score",
            "tensor_core_likelihood",
            "sm_util_p50",
        ]

        available = [f for f in key_features if f in df.columns]
        print("\nKey Workload Characteristics:")
        print(df[available].to_string(index=False))

        if len(df) >= 2:
            pca_df, pca_model, scaler, feature_cols = apply_pca_embedding(
                df, n_components=8
            )

            os.makedirs("models", exist_ok=True)
            joblib.dump(
                {
                    "pca": pca_model,
                    "scaler": scaler,
                    "feature_cols": feature_cols,
                },
                "models/pca_embedding.pkl",
            )

            print("Saved PCA embedding model to models/pca_embedding.pkl")

        print(
            f"\nSaved combined signatures to signatures/all_signatures.csv"
        )
    else:
        print("\nno signatures generated")


if __name__ == "__main__":
    main()
