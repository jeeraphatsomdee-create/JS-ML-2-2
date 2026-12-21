from pathlib import Path
import pandas as pd

ROLE_COLS = ["fighter", "tank", "assassin", "mage", "marksman", "support"]
RAW_FEATURES = ["hp", "ad", "ap", "armor", "mr", "mana", "move_speed"]
DATA_PATH = Path("data_/rov_heroes.csv")


def load_heroes(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=["hero_name"] + ROLE_COLS + RAW_FEATURES)
    df["hero_name"] = df["hero_name"].astype(str).str.strip().replace({"Sinrstrea": "Sinestrea"})
    return df.dropna(subset=["hero_name"]).drop_duplicates("hero_name").copy()


def main() -> None:
    Path("result_csv").mkdir(exist_ok=True)
    df = load_heroes()
    multi_role_count = int((df[ROLE_COLS].sum(axis=1) > 1).sum())
    const_cols = [c for c in RAW_FEATURES if df[c].nunique(dropna=False) <= 1]

    summary = pd.DataFrame([
        {
            "unique_heroes": len(df),
            "multi_role_count": multi_role_count,
            "dropped_constant_cols": ", ".join(const_cols),
        }
    ])
    summary.to_csv("result_csv/01_data_audit.csv", index=False)
    print(f"[Audit] Unique heroes: {len(df)} | multi-role (sum>1): {multi_role_count}")
    if const_cols:
        print(f"[Audit] Dropped constant features: {const_cols}")


if __name__ == "__main__":
    main()
