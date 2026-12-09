from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser(description="Plot minimum-needs fulfillment.")
    parser.add_argument("--input", default="./output/results/selviaria-noise.csv")
    parser.add_argument("--output", default="./output/plots/selviaria-noise.png")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    sns.lineplot(
        x="tick",
        y=r"$\mathcal{EG}_p$",
        style="investment",
        color="gray",
        data=df,
    )
    plt.legend(loc="upper right")
    output_path = Path(args.output)
    if output_path.suffix.lower() != ".png":
        raise ValueError("plot output must use a .png extension")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="png")


if __name__ == "__main__":
    main()
