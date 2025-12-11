import os
import json
import numpy as np
import pandas as pd
import joblib

from signature import (
    compute_workload_signature,
    fit_utilization_model,
    fit_power_model,
)

TRACE_FILE = os.path.join("traces", "resnet101_test", "resnet101_trace.csv")
KERNEL_FILE = os.path.join("traces", "resnet101_test", "resnet101_trace_kernels.csv")

CLASSIFIER_PATH = "models/workload_classifier.pkl"


def build_signature_for_test(trace_file, kernel_file):
    test_model_name = "ResNet101_test"

    sig = compute_workload_signature(trace_file, kernel_file, test_model_name)
    if sig is None:
        raise RuntimeError("failed to compute workload signature")

    sig.update(fit_utilization_model(trace_file))
    sig.update(fit_power_model(trace_file))

    sig["trial_id"] = "ResNet101_test_run"

    return sig


def main():
    print("=" * 60)
    print("RESNET-101 CLASSIFIER TEST")
    print("=" * 60)

    print(f"TRACE_FILE  = {TRACE_FILE}")
    print(f"KERNEL_FILE = {KERNEL_FILE}")

    if not os.path.exists(TRACE_FILE):
        raise FileNotFoundError(f"Trace file not found: {TRACE_FILE}")
    if not os.path.exists(KERNEL_FILE):
        raise FileNotFoundError(f"Kernel file not found: {KERNEL_FILE}")

    if not os.path.exists(CLASSIFIER_PATH):
        raise FileNotFoundError(
            f"{CLASSIFIER_PATH} not found. Train classifier first."
        )

    sig = build_signature_for_test(TRACE_FILE, KERNEL_FILE)

    bundle = joblib.load(CLASSIFIER_PATH)
    clf = bundle["classifier"]
    pca = bundle["pca"]
    scaler = bundle["scaler"]
    feature_cols = bundle["feature_cols"]

    sig_df = pd.DataFrame([sig])

    for col in feature_cols:
        if col not in sig_df.columns:
            sig_df[col] = 0.0

    X = sig_df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    pred = clf.predict(X_pca)[0]

    print("\nPCA coords of this ResNet-101 run:")
    for i, v in enumerate(X_pca[0][:4]):
        print(f"  PC{i+1}: {v:.4f}")

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_pca)[0]
        classes = clf.classes_
        idx_sorted = np.argsort(probs)[::-1]

        print("\nClassifier probabilities:")
        for i in idx_sorted:
            print(f"  {classes[i]:<12} p={probs[i]:.3f}")
    else:
        print("\nClassifier has no predict_proba; only showing label.")

    print(f"\nPredicted model type for ResNet-101 trace: {pred}")


if __name__ == "__main__":
    main()
