import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

IN_DIR = "results"
OUT_DIR = "results"

def extract_row_features(values: np.ndarray) -> dict:

    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]

    if len(vals) == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "range": 0.0,
            "median": 0.0,
            "iqr": 0.0,
            "energy": 0.0,
            "line_length": 0.0,
            "skewness": 0.0,
            "kurtosis": 0.0,
        }

    q75, q25 = np.percentile(vals, [75, 25])
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "range": float(np.max(vals) - np.min(vals)),
        "median": float(np.median(vals)),
        "iqr": float(q75 - q25),
        "energy": float(np.sum(vals ** 2)),
        "line_length": float(np.sum(np.abs(np.diff(vals)))),
        "skewness": float(skew(vals, nan_policy="omit")),
        "kurtosis": float(kurtosis(vals, nan_policy="omit")),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_path = os.path.join(IN_DIR, "eeg_raw.csv")
    raw = pd.read_csv(raw_path)

    x_cols = [c for c in raw.columns if c.startswith("x")]
    print("Raw shape:", raw.shape, "| Channel cols:", len(x_cols))

    rows = []
    for idx in range(len(raw)):
        feats = extract_row_features(raw.loc[idx, x_cols].values)

        for c in x_cols:
            val = pd.to_numeric(raw.loc[idx, c], errors="coerce")
            feats[c] = float(val) if pd.notna(val) else 0.0

        feats["file"] = raw.loc[idx, "file"] if "file" in raw.columns else f"row_{idx}.csv"
        feats["label"] = raw.loc[idx, "label"] if "label" in raw.columns else "UNKNOWN"
        rows.append(feats)

    feat_df = pd.DataFrame(rows)
    front_cols = ["file", "label"]
    other_cols = [c for c in feat_df.columns if c not in front_cols]
    feat_df = feat_df[front_cols + other_cols]

    feat_df[other_cols] = feat_df[other_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    out_path = os.path.join(OUT_DIR, "eeg_features.csv")
    feat_df.to_csv(out_path, index=False)
    print("Feature table shape:", feat_df.shape)
    print("Missing values total:", int(feat_df.isna().sum().sum()))
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
