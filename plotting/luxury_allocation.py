import argparse
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot need fulfillment and luxury allocation results."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "output" / "results" / "selviaria.csv",
        help="Simulation CSV to plot.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "plots" / "luxury-allocation.png",
        help="Output plot path.",
    )
    return parser.parse_args()


def resolve_path(path):
    return path if path.is_absolute() else ROOT / path


def main():
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    if output_path.suffix.lower() != ".png":
        raise ValueError("plot output must use a .png extension")

    import pandas as pd

    df = pd.read_csv(input_path)
    required = {"tick", "investment", r"$\mathcal{EG}_p$"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError("Missing required columns: {}".format(", ".join(missing)))

    profile_columns = sorted(
        {
            column.rsplit("__", 1)[1]
            for column in df.columns
            if column.startswith("baseline_need_fulfillment__")
        },
        key=lambda name: name,
    )
    if not profile_columns:
        profile_columns = sorted(
            {
                column.rsplit("__", 1)[1]
                for column in df.columns
                if column.startswith("luxury_request_rate__")
            },
            key=lambda name: name,
        )

    investments = sorted(df["investment"].unique())
    colors = plt.colormaps["tab10"]
    investment_colors = {
        investment: colors(index % 10)
        for index, investment in enumerate(investments)
    }

    fig = plt.figure(figsize=(11, 12), constrained_layout=True)
    grid = fig.add_gridspec(3, 2)
    axes = [
        [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
        [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])],
    ]
    cumulative_ax = fig.add_subplot(grid[2, :])

    ax = axes[0][0]
    for investment in investments:
        run = df[df["investment"] == investment]
        ax.plot(
            run["tick"],
            run[r"$\mathcal{EG}_p$"],
            label="{:.0%}".format(investment),
            color=investment_colors[investment],
        )
    ax.set(title="Minimum-needs fulfillment", xlabel="Tick", ylabel=r"$\mathcal{EG}_p$")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(title="Investment")

    ax = axes[0][1]
    for profile in profile_columns:
        column = "luxury_request_rate__{}".format(profile)
        if column not in df:
            continue
        for investment in investments:
            run = df[df["investment"] == investment]
            ax.scatter(
                run["tick"],
                run[column] * 100,
                label="{}: {:.0%}".format(profile, investment),
                color=investment_colors[investment],
                marker="o" if profile.endswith("1") else "s",
                s=5,
                alpha=0.5,
                linewidths=0,
            )
    ax.set(
        title="Luxury request rate",
        xlabel="Tick",
        ylabel="Fraction of luxury want requested (%)",
    )
    ax.grid(alpha=0.25)
    ax.legend(title="Profile / investment", fontsize=7, markerscale=1.5, ncol=2)

    ax = axes[1][0]
    good = "Luxury Good"
    requested_column = "luxury_requested_total__{}".format(good)
    fulfilled_column = "luxury_fulfilled_total__{}".format(good)
    if requested_column in df and fulfilled_column in df:
        scale = 1e8
        for investment in investments:
            run = df[df["investment"] == investment]
            color = investment_colors[investment]
            ax.plot(
                run["tick"],
                run[requested_column] * scale,
                color=color,
                linestyle="-",
                label="Requested: {:.0%}".format(investment),
            )
            ax.plot(
                run["tick"],
                run[fulfilled_column] * scale,
                color=color,
                linestyle="--",
                label="Fulfilled: {:.0%}".format(investment),
            )
        ax.set(
            title="Total luxury-good allocation",
            xlabel="Tick",
            ylabel="Units \u00d7 10\u2078",
        )
    else:
        ax.text(
            0.5,
            0.5,
            "Luxury Good allocation columns not found",
            ha="center",
            va="center",
        )
        ax.set(title="Total luxury-good allocation")
    ax.grid(alpha=0.25)
    ax.legend(title="Solid: requested / dashed: fulfilled", fontsize=8)

    ax = axes[1][1]
    for profile in profile_columns:
        increase_column = "wants_increase_ticks__{}".format(profile)
        decrease_column = "wants_decrease_ticks__{}".format(profile)
        if increase_column not in df or decrease_column not in df:
            continue
        for investment in investments:
            run = df[df["investment"] == investment]
            ax.plot(
                run["tick"],
                run[increase_column],
                color=investment_colors[investment],
                linestyle="-",
                label="{} increase: {:.0%}".format(profile, investment),
            )
            ax.plot(
                run["tick"],
                run[decrease_column],
                color=investment_colors[investment],
                linestyle="--",
                alpha=0.7,
                label="{} decrease: {:.0%}".format(profile, investment),
            )
    ax.set(
        title="Cumulative luxury-want decisions",
        xlabel="Tick",
        ylabel="Number of ticks",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)

    ax = cumulative_ax
    has_cumulative_fulfillment = False
    has_fulfillment_columns = False
    for profile in profile_columns:
        cumulative_prefix = "luxury_fulfilled_cumulative__{}__".format(profile)
        per_tick_prefix = "luxury_fulfilled_total__{}__".format(profile)
        cumulative_goods = {
            column[len(cumulative_prefix):]
            for column in df.columns
            if column.startswith(cumulative_prefix)
        }
        per_tick_goods = {
            column[len(per_tick_prefix):]
            for column in df.columns
            if column.startswith(per_tick_prefix)
        }
        for good in sorted(cumulative_goods | per_tick_goods):
            cumulative_column = cumulative_prefix + good
            per_tick_column = per_tick_prefix + good
            if cumulative_column in df:
                values_column = cumulative_column
            elif per_tick_column in df:
                values_column = per_tick_column
            else:
                continue
            has_fulfillment_columns = True
            if not df[values_column].abs().any():
                continue
            has_cumulative_fulfillment = True
            for investment in investments:
                run = df[df["investment"] == investment].sort_values("tick")
                values = (
                    run[values_column]
                    if values_column == cumulative_column
                    else run[values_column].cumsum()
                )
                ax.plot(
                    run["tick"],
                    values,
                    color=investment_colors[investment],
                    linestyle="-" if profile.endswith("1") else "--",
                    label="{} / {} / {:.0%}".format(profile, good, investment),
                )
    if has_cumulative_fulfillment:
        ax.set(
            title="Cumulative luxury fulfillment by profile",
            xlabel="Tick",
            ylabel="Total units fulfilled",
        )
        ax.legend(title="Profile / good / investment", fontsize=7, ncol=2)
    else:
        ax.text(
            0.5,
            0.5,
            (
                "No luxury fulfillment recorded"
                if has_fulfillment_columns
                else "Cumulative luxury fulfillment columns not found"
            ),
            ha="center",
            va="center",
        )
        ax.set(title="Cumulative luxury fulfillment by profile")
    ax.grid(alpha=0.25)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="png", bbox_inches="tight")
    print("Saved plot to {}".format(output_path))


if __name__ == "__main__":
    main()
