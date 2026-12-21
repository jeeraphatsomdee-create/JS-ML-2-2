import decision_tree
import dt_test
import fine_tune
import load_data
import plot_data
import preprocess


def main() -> None:
    load_data.main()
    plot_data.main()
    preprocess.main()
    decision_tree.main()
    fine_tune.main()
    dt_test.main()


if __name__ == "__main__":
    main()
