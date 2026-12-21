from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import DecisionTreeClassifier
from preprocess import get_splits


def main() -> None:
    Path("model").mkdir(exist_ok=True)
    Path("result_csv").mkdir(exist_ok=True)
    Path("result_plot").mkdir(exist_ok=True)

    X_train, _, Y_train, _, features = get_splits()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    param_grid = {
        "estimator__criterion": ["gini", "entropy"],
        "estimator__max_depth": [2, 3, 4, 5, 6],
        "estimator__min_samples_split": [2, 4, 6],
        "estimator__min_samples_leaf": [1, 2, 3, 4],
        "estimator__ccp_alpha": [0.0, 0.001, 0.005, 0.01],
    }
    grid = GridSearchCV(
        MultiOutputClassifier(DecisionTreeClassifier(random_state=42, class_weight="balanced")),
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    ).fit(X_train, Y_train)

    dt_tuned = grid.best_estimator_
    joblib.dump(dt_tuned, "model/dt_best.joblib")

    pd.DataFrame([{"best_cv_f1_macro": round(float(grid.best_score_), 3), **grid.best_params_}]).to_csv(
        "result_csv/05_best_params.csv", index=False
    )

    # Feature importance
    imp_mean = np.mean([est.feature_importances_ for est in dt_tuned.estimators_], axis=0)
    imp = pd.Series(imp_mean, index=features).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=160)
    ax.barh(imp.index, imp.values, color="#3b7a75", height=0.55)
    ax.set_xlabel("Importance")
    ax.set_title("Feature importance (tuned tree)")
    plt.tight_layout()
    plt.savefig("result_plot/05_feature_importance.png", bbox_inches="tight")
    plt.close()

    # Macro F1 vs max_depth
    depths = list(range(1, 16))
    base_params = {
        k.replace("estimator__", ""): v
        for k, v in grid.best_params_.items()
        if k != "estimator__max_depth"
    }
    train_f1_depth, val_f1_depth = [], []
    for d in depths:
        m_full = MultiOutputClassifier(
            DecisionTreeClassifier(**base_params, max_depth=d, class_weight="balanced", random_state=42)
        ).fit(X_train, Y_train)
        train_f1_depth.append(f1_score(Y_train, m_full.predict(X_train), average="macro", zero_division=0))

        fold_scores = []
        for tr_idx, va_idx in cv.split(X_train, Y_train):
            m_fold = MultiOutputClassifier(
                DecisionTreeClassifier(**base_params, max_depth=d, class_weight="balanced", random_state=42)
            ).fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
            fold_scores.append(
                f1_score(Y_train.iloc[va_idx], m_fold.predict(X_train.iloc[va_idx]), average="macro", zero_division=0)
            )
        val_f1_depth.append(float(np.mean(fold_scores)))

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    ax.plot(depths, train_f1_depth, marker="o", label="Train (F1 macro)")
    ax.plot(depths, val_f1_depth, marker="o", label="Validation 5-fold (F1 macro)")
    ax.set_title("Macro F1 vs max_depth")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("F1 (macro)")
    ax.grid(True, alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig("result_plot/05_f1_vs_depth.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
