from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from load_data import RAW_FEATURES, ROLE_COLS, load_heroes


def get_splits(test_size: float = 0.2, random_state: int = 42):
    df = load_heroes().copy()
    df["uses_mana"] = (df["mana"] > 0).astype(int)

    candidates = RAW_FEATURES + ["uses_mana"]
    features = [c for c in candidates if df[c].nunique(dropna=False) > 1]

    X = df[features].copy()
    Y = df[ROLE_COLS].astype(int).copy()

    combo = Y.apply(lambda r: "".join(r.astype(str)), axis=1)
    vc = combo.value_counts()
    strat_key = combo.where(combo.map(vc) >= 2, other="rare")

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state, stratify=strat_key
    )
    return X_train, X_test, Y_train, Y_test, features


def main() -> None:
    Path("result_csv").mkdir(exist_ok=True)
    Path("model").mkdir(exist_ok=True)

    X_train, X_test, Y_train, Y_test, features = get_splits()
    pd.concat([X_train, Y_train], axis=1).to_csv("result_csv/train_data.csv", index=False)
    pd.concat([X_test, Y_test], axis=1).to_csv("result_csv/test_data.csv", index=False)
    joblib.dump(features, "model/features.joblib")
    print(f"[Preprocess] Train: {len(X_train)}, Test: {len(X_test)}, Features: {features}")


if __name__ == "__main__":
    main()
