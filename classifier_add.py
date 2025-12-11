import os
import json

import numpy as np
import pandas as pd
import joblib
from sklearn.neighbors import KNeighborsClassifier

from signature import (
    compute_workload_signature,
    fit_utilization_model,  
    # fit_power_model,  
)

SIGNATURE_CSV = "signatures/all_signatures.csv"
PCA_MODEL_PATH = "models/pca_embedding.pkl"
CLASSIFIER_PATH = "models/workload_classifier.pkl"

MODEL_NAME_MAP = {
    "resnet": "ResNet",
    "transformer": "Transformer",
    "mlp": "MLP",
    "lstm": "LSTM",
    "gnn": "GNN",
    "vit": "ViT",
}


def list_model_pairs(run_folder):
    if not os.path.isdir(run_folder):
        raise FileNotFoundError(f"Run folder '{run_folder}' does not exist")

    files = os.listdir(run_folder)
    model_pairs = []

    for fname in files:
        if not fname.endswith("_trace.csv"):
            continue
        if fname.endswith("_kernels.csv"):
            continue

        model_key = fname.replace("_trace.csv", "")
        trace_path = os.path.join(run_folder, fname)
        kernel_name = f"{model_key}_trace_kernels.csv"
        kernel_path = os.path.join(run_folder, kernel_name)

        if not os.path.exists(kernel_path):
            print(f"  [skip] {fname}: missing {kernel_name}")
            continue

        model_pairs.append((model_key, trace_path, kernel_path))

    return model_pairs


def infer_model_name(model_key):
    key = model_key.lower()
    if key in MODEL_NAME_MAP:
        return MODEL_NAME_MAP[key]
    return model_key.capitalize()


def build_signature(run_id, model_key, trace_path, kernel_path):
    model_name = infer_model_name(model_key)
    trial_id = f"{run_id}_{model_key}"

    sig = compute_workload_signature(trace_path, kernel_path, model_name)
    if sig is None:
        raise RuntimeError(f"Failed to compute signature for {trace_path}")

    sig["model_name"] = model_name
    sig["trial_id"] = trial_id

    return sig


def load_existing_signatures():
    if os.path.exists(SIGNATURE_CSV):
        return pd.read_csv(SIGNATURE_CSV)
    else:
        return pd.DataFrame()


def append_signatures(existing_df, new_sigs):
    new_df = pd.DataFrame(new_sigs)

    if existing_df.empty:
        df = new_df
    else:
        if "trial_id" in existing_df.columns and "trial_id" in new_df.columns:
            existing_ids = set(existing_df["trial_id"].astype(str).tolist())
            new_df = new_df[~new_df["trial_id"].astype(str).isin(existing_ids)]
        df = pd.concat([existing_df, new_df], ignore_index=True)

    os.makedirs(os.path.dirname(SIGNATURE_CSV), exist_ok=True)
    df.to_csv(SIGNATURE_CSV, index=False)
    return df, new_df


def load_pca_bundle():
    if not os.path.exists(PCA_MODEL_PATH):
        raise FileNotFoundError(
            f"{PCA_MODEL_PATH} not found. Run signature.py once to build PCA."
        )
    bundle = joblib.load(PCA_MODEL_PATH)
    return bundle["pca"], bundle["scaler"], bundle["feature_cols"]


def retrain_classifier(df, pca, scaler, feature_cols, n_neighbors=3):
    if "model_name" not in df.columns:
        raise RuntimeError("'model_name' column missing in signatures CSV.")

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    y = df["model_name"].values

    clf = KNeighborsClassifier(
        n_neighbors=n_neighbors, weights="distance", metric="euclidean"
    )
    clf.fit(X_pca, y)

    os.makedirs(os.path.dirname(CLASSIFIER_PATH), exist_ok=True)
    joblib.dump(
        {
            "classifier": clf,
            "pca": pca,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "label_col": "model_name",
        },
        CLASSIFIER_PATH,
    )

    return clf


def classify_and_save_embeddings(new_sigs, df_all, clf, pca, scaler, feature_cols):

    if len(new_sigs) == 0:
        return

    df_new = pd.DataFrame(new_sigs)

    for col in feature_cols:
        if col not in df_new.columns:
            df_new[col] = 0.0

    X_vals = df_new[feature_cols].values
    X_vals = np.nan_to_num(X_vals, nan=0.0)
    X_scaled = scaler.transform(X_vals)
    X_pca = pca.transform(X_scaled)

    for col in feature_cols:
        if col not in df_all.columns:
            df_all[col] = 0.0

    X_all = df_all[feature_cols].values
    X_all = np.nan_to_num(X_all, nan=0.0)
    X_all_scaled = scaler.transform(X_all)
    X_all_pca = pca.transform(X_all_scaled)

    os.makedirs("classified_runs", exist_ok=True)

    has_proba = hasattr(clf, "predict_proba")
    if has_proba:
        probs_all = clf.predict_proba(X_pca)
        classes = clf.classes_
    else:
        probs_all = None
        classes = None

    print("\nClassification of new runs:")
    for i, sig in enumerate(new_sigs):
        coords = X_pca[i]
        trial_id = sig["trial_id"]
        model_name = sig["model_name"]

        pred = clf.predict(X_pca[i:i+1])[0]

        print(f"\n  trial_id={trial_id}")
        print(f"    true label (assigned): {model_name}")
        print(f"    predicted model type:  {pred}")
        print("    PCA coords (first 4):")
        for j, v in enumerate(coords[:4]):
            print(f"      PC{j+1}: {v:.4f}")

        probs_dict = {}
        if has_proba:
            probs = probs_all[i]
            idx_sorted = np.argsort(probs)[::-1]
            print("    Classifier probabilities:")
            for idx in idx_sorted:
                cname = classes[idx]
                p = float(probs[idx])
                probs_dict[cname] = p
                print(f"      {cname:<12} p={p:.3f}")

        # nearest neighbors in PCA space
        dists = np.linalg.norm(X_all_pca - coords, axis=1)
        k = min(5, len(df_all))
        idx_sorted_nn = np.argsort(dists)[:k]

        print("    Nearest neighbors (PCA space):")
        for idx in idx_sorted_nn:
            row = df_all.iloc[idx]
            nn_trial = row.get("trial_id", "N/A")
            nn_model = row.get("model_name", "N/A")
            dist = float(dists[idx])
            print(f"      trial_id={nn_trial}, model_name={nn_model}, dist={dist:.4f}")

        out_path = os.path.join(
            "classified_runs", f"{trial_id}_embedding.json"
        )
        payload = {
            "model_name": model_name,
            "trial_id": trial_id,
            "predicted_model_type": pred,
            "pca_coords": {f"pc{j+1}": float(v) for j, v in enumerate(coords)},
        }
        if probs_dict:
            payload["class_probabilities"] = probs_dict

        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)


def main():
    print("=" * 60)
    print("UPDATE SIGNATURES + CLASSIFIER FROM MULTIPLE RUN FOLDERS")
    print("=" * 60)

    run_folders = [os.path.join("traces", str(i)) for i in range(1, 16)]

    existing = load_existing_signatures()
    existing_ids = set()
    if "trial_id" in existing.columns:
        existing_ids = set(existing["trial_id"].astype(str).tolist())

    all_new_sigs = []

    for RUN_FOLDER in run_folders:

        print(f"\n=== Processing RUN_FOLDER = {RUN_FOLDER} ===")

        if not os.path.isdir(RUN_FOLDER):
            print(f"  [skip] folder not found")
            continue

        model_pairs = list_model_pairs(RUN_FOLDER)
        if not model_pairs:
            print("  [skip] no *_trace.csv pairs found")
            continue

        print(f"  Found {len(model_pairs)} workloads:")
        for m, t, k in model_pairs:
            print(f"    - {m}: trace={os.path.basename(t)}, kernels={os.path.basename(k)}")

        run_new_sigs = []

        run_id = os.path.basename(RUN_FOLDER)

        for model_key, trace_path, kernel_path in model_pairs:
            trial_id = f"{run_id}_{model_key}"

            if trial_id in existing_ids:
                print(f"  [skip] trial_id={trial_id} already exists.")
                continue

            print(f"  [new] building signature for {trial_id}")
            sig = build_signature(run_id, model_key, trace_path, kernel_path)
            run_new_sigs.append(sig)

        all_new_sigs.extend(run_new_sigs)


    if not all_new_sigs:
        print("\nNo new signatures detected across all runs")
        return
      
    df_all, df_new = append_signatures(existing, all_new_sigs)
    print(f"\nAppended {len(df_new)} new signatures total.")
    print(f"Total signatures now: {len(df_all)}")
    print("Models present:", ", ".join(sorted(df_all["model_name"].unique())))

    pca, scaler, feature_cols = load_pca_bundle()
    clf = retrain_classifier(df_all, pca, scaler, feature_cols, n_neighbors=3)
    print(f"\nClassifier retrained and saved to {CLASSIFIER_PATH}")

    classify_and_save_embeddings(all_new_sigs, df_all, clf, pca, scaler, feature_cols)

    print("\nCompleted processing of all run folders 1–15.")


if __name__ == "__main__":
    main()
