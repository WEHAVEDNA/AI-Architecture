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

def compute_phase_invariant_features(df):

    features = {}

    if len(df) == 0:
        return features

    sm_util = df["sm_util"].values / 100.0  # -> [0,1]
    mem_util = df["mem_util"].values / 100.0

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

    power = df["power"].values
    features.update(compute_distribution_features(pd.Series(power), "power"))

    power_norm = (power - np.min(power)) / (np.max(power) - np.min(power) + 1e-9)

    features["power_efficiency"] = float(np.mean(power) / (sm_mean + 1e-6))

    if len(power) > 1:
        corr_pw = np.corrcoef(power, sm_util)[0, 1]
        features["power_util_corr"] = float(
            corr_pw if not np.isnan(corr_pw) else 0.0
        )
    else:
        features["power_util_corr"] = 0.0

    if "mem_used_mb" in df.columns:
        mem_used = df["mem_used_mb"].values
        features["mem_usage_mean"] = float(np.mean(mem_used))
        features["mem_usage_std"] = float(np.std(mem_used))
        features["mem_usage_cv"] = float(
            np.std(mem_used) / (np.mean(mem_used) + 1e-6)
        )

    if "mem_clock_mhz" in df.columns:
        mem_bw = mem_util * df["mem_clock_mhz"].values
        if np.max(mem_bw) > 0:
            features["mem_bw_normalized"] = float(
                np.mean(mem_bw) / np.max(mem_bw)
            )

    if "sm_clock_mhz" in df.columns:
        sm_clock = df["sm_clock_mhz"].values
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
        total_power = power_spec[1:].sum()  # ignore DC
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


    power_signals = []

    power_util_corr = features.get("power_util_corr", None)
    power_p90 = features.get("power_p90", None)
    P_idle = features.get("P_idle", None)
    alpha = features.get("alpha", None)
    beta = features.get("beta", None)

    if power_util_corr is not None:
        s = (power_util_corr - 0.5) / 0.4
        power_signals.append(np.clip(s, 0.0, 1.5))

    if (power_p90 is not None) and (P_idle is not None) and (alpha is not None):
        effective_alpha = alpha if abs(alpha) > 1e-3 else 1.0
        load_factor = (power_p90 - P_idle) / (effective_alpha + 1e-6)
        # 1.0 -> 0.7, 1.5+ -> ~1
        s = (load_factor - 0.7) / 0.8
        power_signals.append(np.clip(s, 0.0, 1.5))

    if beta is not None:
        s = (beta - 1.0) / 0.3   # 1.0 -> 0, 1.3 -> 1
        power_signals.append(np.clip(s, 0.0, 1.5))

    power_block = np.mean(power_signals) if power_signals else 0.5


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
        0.35 * util_block +
        0.35 * shape_block +
        0.20 * power_block +
        0.10 * compute_block
    )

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

    phase_features = compute_phase_invariant_features(df)
    signature.update(phase_features)

    kernel_features = compute_kernel_invariant_features(kernel_file)
    signature.update(kernel_features)

    signature["tensor_core_likelihood"] = compute_tensor_core_likelihood(
        signature
    )

    compute_score = 0.0
    if "sm_util_p50" in signature and "mem_util_p50" in signature:
        compute_score = (
            signature["sm_util_p50"] / 100.0
        ) * (1.0 - signature["mem_util_p50"] / 100.0)
    signature["compute_heavy_score"] = float(compute_score)

    memory_score = 0.0
    if "mem_util_p50" in signature:
        memory_score = signature["mem_util_p50"] / 100.0
        if "bwd_fwd_ratio" in signature:
            memory_score *= np.clip(
                (signature["bwd_fwd_ratio"] - 2.0) / 1.5, 0, 1
            )
    signature["memory_heavy_score"] = float(memory_score)

    signature["balanced_score"] = float(
        1.0 - abs(compute_score - memory_score)
    )

    print(f"  extracted {len(signature)} features")
    print(f"    Compute-heavy: {signature['compute_heavy_score']:.2f}")
    print(f"    Memory-heavy:  {signature['memory_heavy_score']:.2f}")
    print(f"    Tensor Core:   {signature['tensor_core_likelihood']:.2f}")

    return signature

def apply_pca_embedding(signatures_df, n_components=8):
    numeric_cols = signatures_df.select_dtypes(include=[np.number]).columns

    numeric_cols = [
        col
        for col in numeric_cols
        if col not in ["num_samples", "duration_sec"]
    ]

    X = signatures_df[numeric_cols].values
    X = np.nan_to_num(X, nan=0.0)

    if X.shape[0] < 2:
        raise ValueError("Need at least 2 models for PCA")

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


def fit_power_model(trace_file):
    df = pd.read_csv(trace_file)
    if "sm_util" not in df.columns or "power" not in df.columns:
        return {"P_idle": 0.0, "alpha": 0.0, "beta": 1.0}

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
            "trace": "traces/5/resnet_trace.csv",
            "kernels": "traces/5/resnet_trace_kernels.csv",
        },
        "Transformer": {
            "trace": "traces/5/transformer_trace.csv",
            "kernels": "traces/5/transformer_trace_kernels.csv",
        },
        "MLP": {
            "trace": "traces/5/mlp_trace.csv",
            "kernels": "traces/5/mlp_trace_kernels.csv",
        },
        "LSTM": {
            "trace": "traces/5/lstm_trace.csv",
            "kernels": "traces/5/lstm_trace_kernels.csv",
        },
        "GNN": {
            "trace": "traces/5/gnn_trace.csv",
            "kernels": "traces/5/gnn_trace_kernels.csv",
        },
        "ViT": {
            "trace": "traces/5/vit_trace.csv",
            "kernels": "traces/5/vit_trace_kernels.csv",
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

        util_params = fit_utilization_model(trace_file)
        signature.update(util_params)

        power_params = fit_power_model(trace_file)
        signature.update(power_params)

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
            "model_name",
            "compute_heavy_score",
            "memory_heavy_score",
            "tensor_core_likelihood",
            "sm_util_p50",
            "power_p50",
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
