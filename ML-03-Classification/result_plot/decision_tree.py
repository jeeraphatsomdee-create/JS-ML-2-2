from pathlib import Path
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold, cross_val_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import DecisionTreeClassifier
from preprocess import get_splits


def main() -> None:
    Path("model").mkdir(exist_ok=True)
    Path("result_csv").mkdir(exist_ok=True)

    X_train, _, Y_train, _, _ = get_splits()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    dummy = MultiOutputClassifier(DummyClassifier(strategy="prior", random_state=42)).fit(X_train, Y_train)
    dt_base = MultiOutputClassifier(
        DecisionTreeClassifier(random_state=42, class_weight="balanced")
    ).fit(X_train, Y_train)

    joblib.dump(dummy, "model/dt_dummy.joblib")
    joblib.dump(dt_base, "model/dt_base.joblib")

    dummy_cv = float(cross_val_score(dummy, X_train, Y_train, cv=cv, scoring="f1_macro").mean())
    base_cv = float(cross_val_score(dt_base, X_train, Y_train, cv=cv, scoring="f1_macro").mean())

    df_cv = pd.DataFrame([
        {"model": "dummy", "cv_f1_macro": round(dummy_cv, 3)},
        {"model": "baseline", "cv_f1_macro": round(base_cv, 3)},
    ])
    df_cv.to_csv("result_csv/04_baseline_cv.csv", index=False)
    print(df_cv.to_string(index=False))


if __name__ == "__main__":
    main()
