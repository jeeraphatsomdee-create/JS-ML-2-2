import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
K_MAIN = 5
RANDOM_STATE = 42

def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    drop_cols = [c for c in ["file", "label", "mean"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    num_df = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    valid_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=False) > 1]
    return df, valid_cols, num_df[valid_cols].to_numpy(dtype=float)

def run_elbow(X, k_min=2, k_max=10):
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        rows.append([k, model.inertia_, sil])
        print(f"k = {k} | inertia = {model.inertia_:.2f} | silhouette = {sil:.4f}")
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])

def save_crosstab(df_result, cluster_col, out_path):
    ct = pd.crosstab(df_result["label"], df_result[cluster_col])
    ct.to_csv(out_path)

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df, feature_cols, X_raw = load_features()
    print(f"Use {len(feature_cols)} features:", feature_cols)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)
    print(f"\n--- Train K-Means k = {K_MAIN} ---")
    km5 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k5 = km5.fit_predict(X)
    print("--- Train K-Means k = 2 ---")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = km2.fit_predict(X)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", np.round(pca.explained_variance_ratio_, 3))

    result = pd.DataFrame({
        "file": df["file"] if "file" in df.columns else [f"row_{i}.csv" for i in range(len(df))],
        "label": df["label"] if "label" in df.columns else ["UNKNOWN"] * len(df),
        "cluster_k5": cluster_k5,
        "cluster_k2": cluster_k2,
        "pc1": X_pca[:, 0],
        "pc2": X_pca[:, 1],
    })
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    centers = pd.DataFrame(scaler.inverse_transform(km5.cluster_centers_), columns=feature_cols)
    centers.insert(0, "cluster", range(K_MAIN))
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    save_crosstab(result, "cluster_k5", os.path.join(OUT_DIR, "crosstab_k5.csv"))
    save_crosstab(result, "cluster_k2", os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print("\nCluster size (k=5):")
    print(result["cluster_k5"].value_counts().sort_index())
    print("Saved -> results/elbow_result.csv, cluster_result.csv, cluster_centers.csv, crosstab_k5.csv, crosstab_k2.csv")
