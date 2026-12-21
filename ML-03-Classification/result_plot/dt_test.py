from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    hamming_loss,
    jaccard_score,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)
from load_data import ROLE_COLS
from preprocess import get_splits

CM_ORDER = ["assassin", "fighter", "mage", "marksman", "support", "tank"]


def eval_scores(y_true, y_pred) -> dict:
    return {
        "subset_acc": round(float(accuracy_score(y_true, y_pred)), 3),
        "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 3),
        "jaccard_samples": round(float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)), 3),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 3),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 3),
    }


def to_primary_role(y_arr: np.ndarray) -> list[str]:
    out = []
    for row in y_arr:
        ones = np.where(row == 1)[0]
        out.append(ROLE_COLS[ones[0]] if len(ones) > 0 else ROLE_COLS[0])
    return out


def main() -> None:
    Path("result_csv").mkdir(exist_ok=True)
    Path("result_plot").mkdir(exist_ok=True)

    _, X_test, _, Y_test, _ = get_splits()
    dummy = joblib.load("model/dt_dummy.joblib")
    dt_base = joblib.load("model/dt_base.joblib")
    dt_tuned = joblib.load("model/dt_best.joblib")

    comp_rows = []
    for name, model in [("dummy", dummy), ("baseline", dt_base), ("tuned", dt_tuned)]:
        pred = model.predict(X_test)
        comp_rows.append({"model": name, **eval_scores(Y_test, pred)})
    pd.DataFrame(comp_rows).to_csv("result_csv/06_model_comparison.csv", index=False)

    tuned_pred = dt_tuned.predict(X_test)
    print(classification_report(Y_test, tuned_pred, target_names=ROLE_COLS, zero_division=0))

    mcm = multilabel_confusion_matrix(Y_test, tuned_pred)
    role_rows = []
    for i, role in enumerate(ROLE_COLS):
        tn, fp, fn, tp = mcm[i].ravel()
        y_t = Y_test[role].values
        y_p = tuned_pred[:, i]
        role_rows.append({
            "role": role,
            "support": int(y_t.sum()),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 3),
            "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 3),
            "f1": round(float(f1_score(y_t, y_p, zero_division=0)), 3),
        })
    role_df = pd.DataFrame(role_rows)
    role_df.to_csv("result_csv/06_per_role_metrics.csv", index=False)
    print(role_df.to_string(index=False))

    cm_6x6 = confusion_matrix(
        to_primary_role(Y_test.values),
        to_primary_role(tuned_pred),
        labels=CM_ORDER,
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=160)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_6x6, display_labels=CM_ORDER)
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    plt.xticks(rotation=35, ha="right")
    ax.set_title("Confusion matrix - tuned")
    plt.tight_layout()
    plt.savefig("result_plot/06_confusion_matrix_tuned.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
