import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def plot_age_hist(
    datasets,
    bins=20,
    mode="count",   # "density" | "count" | "fraction"
    alpha=0.7,
    figsize=(7, 4),
    title="Age distribution",
    out_png="age_distribution.png",
):
    """
    mode:
      - "density": matplotlib density=True (PDF-like), area integrates to 1
      - "count": absolute counts
      - "fraction": each bin shows fraction of samples (counts / N)
    """
    plt.figure(figsize=figsize)

    for name, df in datasets:
        ages = df["age"].dropna().to_numpy()

        if mode == "density":
            plt.hist(ages, bins=bins, alpha=alpha, label=name, density=True)

        elif mode == "count":
            plt.hist(ages, bins=bins, alpha=alpha, label=name, density=False)

        elif mode == "fraction":
            w = np.ones_like(ages, dtype=float) / len(ages)
            plt.hist(ages, bins=bins, alpha=alpha, label=name, weights=w, density=False)

        else:
            raise ValueError("Unknown mode: {}".format(mode))

    plt.xlabel("Age (years)")

    if mode == "density":
        plt.ylabel("Density")
    elif mode == "count":
        plt.ylabel("Count")
    else:
        plt.ylabel("Fraction per bin")

    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--balanced", action="store_true",
                        help="Use balanced BHB csv if set")
    args = parser.parse_args()

    # 固定 HCP / Quanta
    hcp_csv = "/home/yren/data/BA_fmri/hcp_aging/labels.csv"
    quanta_csv = "/home/yren/data/BA_fmri/quanta/labels.csv"

    # 根据 balanced flag 选择 BHB
    if args.balanced:
        bhb_train_csv = "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced.csv"
        bhb_train_csv_balanced_all = "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all.csv"

        # bhb_test_csv = "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced.csv"
        bhb_status = "Balanced"
    else:
        bhb_train_csv = "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw.csv"
        bhb_train_csv_balanced_all = "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all.csv"
        # bhb_test_csv = "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw.csv"
        bhb_status = "Original"

    # 读数据
    hcp = pd.read_csv(hcp_csv)
    quanta = pd.read_csv(quanta_csv)
    bhb_train = pd.read_csv(bhb_train_csv)
    bhb_train_csv_balanced_all = pd.read_csv(bhb_train_csv_balanced_all)

    # bhb_test = pd.read_csv(bhb_test_csv)

    datasets = [
        ("HCP-Aging", hcp),
        ("Quanta", quanta),
        ("BHB_train", bhb_train),
        ("BHB_train_balanced_all", bhb_train_csv_balanced_all),
    ]

    base_title = "Age distribution (BHB: {})".format(bhb_status)

    # density
    plot_age_hist(
        datasets,
        bins=20,
        mode="density",
        title=base_title + " | Density",
        out_png="age_distribution_density_{}.png".format(bhb_status.lower())
    )

    # count
    plot_age_hist(
        datasets,
        bins=20,
        mode="count",
        title=base_title + " | Count",
        out_png="age_distribution_count_{}.png".format(bhb_status.lower())
    )

    # fraction
    plot_age_hist(
        datasets,
        bins=20,
        mode="fraction",
        title=base_title + " | Fraction",
        out_png="age_distribution_fraction_{}.png".format(bhb_status.lower())
    )
