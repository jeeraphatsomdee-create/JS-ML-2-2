import os
import pandas as pd

DATA_FILE = "features_raw.csv"
OUT_DIR = "results"

def load_features_raw(csv_path: str = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    empty_cols = [
        c for c in df.columns
        if str(c).strip() == "" or str(c).startswith("Unnamed:")
    ]
    if empty_cols:
        df = df.drop(columns=empty_cols)

    df = df.dropna(how="all").reset_index(drop=True)

    signal_df = df.apply(pd.to_numeric, errors="coerce")
    signal_df = signal_df.dropna(how="all").reset_index(drop=True)

    n_samples = len(signal_df)
    out = pd.DataFrame({
        "file": [f"row_{i}.csv" for i in range(n_samples)],
        "folder": ["RAW"] * n_samples,
        "label": ["UNKNOWN"] * n_samples,
    })

    x_cols = {col: f"x{idx}" for idx, col in enumerate(signal_df.columns)}
    out = pd.concat([out, signal_df.rename(columns=x_cols)], axis=1)
    return out

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_features_raw(DATA_FILE)
    print("Data shape:", df.shape)
    print("Channel columns count:", len([c for c in df.columns if c.startswith("x")]))
    print("Missing values total:", int(df.isna().sum().sum()))

    out_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)
