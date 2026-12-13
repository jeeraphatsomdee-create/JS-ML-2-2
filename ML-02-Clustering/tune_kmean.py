import os
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from evaluation import purity_score

OUT_DIR = "results"
RANDOM_STATE = 42

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def load_valid_features(df: pd.DataFrame):
    drop_cols = [c for c in ["file", "label", "mean"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    num_df = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    num_df = num_df.replace([np.inf, -np.inf], 0.0)
    valid_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=False) > 1]
    return valid_cols, num_df[valid_cols].to_numpy(dtype=float)


def has_usable_labels(labels) -> bool:
    arr = np.asarray(labels)
    if arr.size == 0 or len(np.unique(arr)) <= 1:
        return False
    return not all(str(v).strip().upper() in ["", "UNKNOWN", "NAN", "NONE"] for v in np.unique(arr))


def run_one(X, label_5, label_2, use_gt_5, use_gt_2, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=seed,
    )
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    sil = float(silhouette_score(X, cluster)) if len(np.unique(cluster)) > 1 else 0.0
    ari_5 = float(adjusted_rand_score(label_5, cluster)) if use_gt_5 else 0.0
    nmi_5 = float(normalized_mutual_info_score(label_5, cluster)) if use_gt_5 else 0.0
    pur_5 = purity_score(label_5, cluster) if use_gt_5 else 0.0
    ari_2 = float(adjusted_rand_score(label_2, cluster)) if use_gt_2 else 0.0
    pur_2 = purity_score(label_2, cluster) if use_gt_2 else 0.0

    return {
        "inertia": float(model.inertia_),
        "n_iter": int(model.n_iter_),
        "time_sec": float(used_time),
        "silhouette": sil,
        "ARI_5class": ari_5,
        "NMI_5class": nmi_5,
        "purity_5class": pur_5,
        "ARI_seizure": ari_2,
        "purity_seizure": pur_2,
    }, cluster


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    feature_cols, X_raw = load_valid_features(df)

    label_5 = df["label"] if "label" in df.columns else pd.Series(["UNKNOWN"] * len(df))
    label_2 = label_5.apply(lambda x: "seizure" if str(x).strip().upper() == "E" else "non-seizure")
    use_gt_5 = has_usable_labels(label_5)
    use_gt_2 = has_usable_labels(label_2)

    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(X_raw)

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = (
        len(SCALER_LIST)
        * len(K_LIST)
        * len(INIT_LIST)
        * len(N_INIT_LIST)
        * len(MAX_ITER_LIST)
        * len(ALGORITHM_LIST)
    )
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(
                                X_scaled[scaler],
                                label_5,
                                label_2,
                                use_gt_5,
                                use_gt_2,
                                k,
                                init,
                                n_init,
                                max_iter,
                                algorithm,
                                RANDOM_STATE,
                            )
                            row = {
                                "scaler": scaler,
                                "k": k,
                                "init": init,
                                "n_init": n_init,
                                "max_iter": max_iter,
                                "algorithm": algorithm,
                            }
                            row.update(score)
                            rows.append(row)
                            count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = [
        "scaler",
        "k",
        "init",
        "n_init",
        "max_iter",
        "algorithm",
        "silhouette",
        "ARI_5class",
        "purity_5class",
        "ARI_seizure",
        "purity_seizure",
    ]
    print(best_per_k[show_cols].to_string(index=False))

    top_ari = tuning[tuning["k"] == 5].sort_values("ARI_5class", ascending=False).head(10)
    top_ari.to_csv(os.path.join(OUT_DIR, "tuning_top10_ari.csv"), index=False)
    print("\nTop 5 settings by ARI (k=5, reference only):")
    print(top_ari[show_cols].head(5).to_string(index=False))

    # ---------- Experiment 2: stability with 10 seeds ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=5) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(
                    X_scaled["standard"],
                    label_5,
                    label_2,
                    use_gt_5,
                    use_gt_2,
                    5,
                    init,
                    n_init,
                    300,
                    "lloyd",
                    seed,
                )
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = (
        stability.groupby(["init", "n_init"])
        .agg(
            inertia_mean=("inertia", "mean"),
            inertia_std=("inertia", "std"),
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            ARI_mean=("ARI_5class", "mean"),
            ARI_std=("ARI_5class", "std"),
        )
        .round(4)
    )
    print(summary)

    # ---------- Train the tuned model (k=5) ----------
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == 5)].iloc[0]
    print(
        "\nTuned model (standard, k=5): init =",
        tuned["init"],
        ", n_init =",
        tuned["n_init"],
        ", max_iter =",
        tuned["max_iter"],
        ", algorithm =",
        tuned["algorithm"],
    )

    _, cluster = run_one(
        X_scaled["standard"],
        label_5,
        label_2,
        use_gt_5,
        use_gt_2,
        5,
        tuned["init"],
        int(tuned["n_init"]),
        int(tuned["max_iter"]),
        tuned["algorithm"],
        RANDOM_STATE,
    )

    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    result = base[["file", "label", "pc1", "pc2"]].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    ct = pd.crosstab(result["label"], result["cluster_tuned"])
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
    print(ct)

    print(
        "\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_top10_ari.csv, tuning_stability.csv,"
    )
    print("         cluster_result_tuned.csv, crosstab_tuned.csv")
