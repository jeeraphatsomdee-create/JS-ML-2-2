from pathlib import Path
import matplotlib.pyplot as plt
from load_data import ROLE_COLS, load_heroes


def main() -> None:
    Path("result_plot").mkdir(exist_ok=True)
    df = load_heroes()

    role_counts = df[ROLE_COLS].sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    bars = ax.barh(role_counts.index, role_counts.values, color="#3b7a75")
    ax.set_xlabel("Hero count")
    ax.set_title("Role distribution (rov_heroes.csv)")
    ax.bar_label(bars, padding=3)
    plt.tight_layout()
    plt.savefig("result_plot/02_role_distribution.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
