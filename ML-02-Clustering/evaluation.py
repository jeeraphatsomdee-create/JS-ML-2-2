import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
OUT_DIR = "results"

def purity_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    total = 0
    for c in np.unique(y_pred):
        mask = y_pred == c
        if np.any(mask):
            _, counts = np.unique(y_true[mask], return_counts=True)
            total += int(np.max(counts))
    return float(total / len(y_true))

def load_scaled_features():
    feat_path = os.path.join(OUT_DIR, "eeg_features.csv")
    df = pd.read_csv(feat_path)
    drop_cols = [c for c in ["file", "label", "mean"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    num_df = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    valid_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=False) > 1]
    X = StandardScaler().fit_transform(num_df[valid_cols].to_numpy(dtype=float))
    return X

def evaluate_clustering(X, labels_true, labels_pred, model_name: str) -> dict:
    has_ground_truth = (
        labels_true is not None
        and len(np.unique(labels_true)) > 1
        and not all(str(v).strip().upper() in ["", "UNKNOWN", "NAN", "NONE"] for v in np.unique(labels_true))
    )

    sil = float(silhouette_score(X, labels_pred)) if len(np.unique(labels_pred)) > 1 else 0.0
    db = float(davies_bouldin_score(X, labels_pred)) if len(np.unique(labels_pred)) > 1 else 0.0
    ch = float(calinski_harabasz_score(X, labels_pred)) if len(np.unique(labels_pred)) > 1 else 0.0

    if has_ground_truth:
        ari = float(adjusted_rand_score(labels_true, labels_pred))
        nmi = float(normalized_mutual_info_score(labels_true, labels_pred))
        pur = purity_score(labels_true, labels_pred)
    else:
        ari = 0.0
        nmi = 0.0
        pur = 0.0

    return {
        "model": model_name,
        "silhouette": round(sil, 4),
        "ARI": round(ari, 4),
        "NMI": round(nmi, 4),
        "purity": round(pur, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
    }

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res_path = os.path.join(OUT_DIR, "cluster_result.csv")
    res = pd.read_csv(res_path)
    X = load_scaled_features()

    y_true = res["label"] if "label" in res.columns else None
    rows = []

    if "cluster_k5" in res.columns:
        rows.append(evaluate_clustering(X, y_true, res["cluster_k5"], "KMeans (k=5)"))
    if "cluster_k2" in res.columns:
        rows.append(evaluate_clustering(X, y_true, res["cluster_k2"], "KMeans (k=2)"))

    ev_df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "evaluation.csv")
    ev_df.to_csv(out_path, index=False)

    print("=== Clustering Evaluation ===")
    print(ev_df.to_string(index=False))
    print("Saved ->", out_path)
  
if __name__ == "__main__":
    main()
