import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_economy import (
    _load_strategy_population,
    _population_with_strategy_mix,
    _strategy_definitions,
    generate_data,
)


def _integer_compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for remainder in _integer_compositions(total - first, parts - 1):
            yield (first,) + remainder


def _deviation_mix(resident_shares, mutant_strategy, probe_share):
    return {
        strategy: (1 - probe_share) * share
        + (probe_share if strategy == mutant_strategy else 0)
        for strategy, share in resident_shares.items()
    }


def _strategy_metrics(results, population, strategy_by_profile):
    profiles_by_strategy = {}
    for profile, strategy in strategy_by_profile.items():
        profiles_by_strategy.setdefault(strategy, []).append(profile)

    metrics_by_investment = {}
    for investment, frame in results.groupby("investment", sort=False):
        metrics_by_strategy = {}
        for strategy, profiles in profiles_by_strategy.items():
            citizen_count = sum(population.counts[profile] for profile in profiles)
            metrics = (
                ("private_utility", "private_utility__{}"),
                ("needs_satisfaction", "private_needs_met__{}"),
                ("need_fulfillment", "private_need_fulfillment__{}"),
            )
            values = {}
            for metric, column_template in metrics:
                weighted_mean = sum(
                    frame[column_template.format(profile)].astype(float)
                    * population.counts[profile]
                    for profile in profiles
                ) / citizen_count
                values[metric] = float(weighted_mean.mean())
            metrics_by_strategy[strategy] = values
        metrics_by_investment[float(investment)] = metrics_by_strategy
    return metrics_by_investment


def _summarize_deviations(results, strategies, nash_tolerance):
    grouping = ["mixture_id", "investment", "mutant_strategy"]
    deviation_summary = (
        results.groupby(grouping)
        .agg(
            mean_deviation_regret=("deviation_regret", "mean"),
            std_deviation_regret=("deviation_regret", "std"),
            seed_count=("deviation_regret", "count"),
            mean_mutant_private_utility=("mutant_private_utility", "mean"),
            mean_resident_private_utility=("resident_private_utility", "mean"),
        )
        .reset_index()
    )
    deviation_summary["std_deviation_regret"] = deviation_summary[
        "std_deviation_regret"
    ].fillna(0.0)
    deviation_summary["deviation_regret_standard_error"] = (
        deviation_summary["std_deviation_regret"]
        / np.sqrt(deviation_summary["seed_count"])
    )

    regret_wide = deviation_summary.pivot(
        index=["mixture_id", "investment"],
        columns="mutant_strategy",
        values="mean_deviation_regret",
    )
    regret_wide = regret_wide.reindex(columns=strategies)
    regret_wide.columns = [
        "mean_deviation_regret__{}".format(strategy)
        for strategy in regret_wide.columns
    ]
    share_columns = [
        "baseline_share__{}".format(strategy)
        for strategy in strategies
    ]
    metadata = (
        results.groupby(["mixture_id", "investment"], as_index=False)[share_columns]
        .first()
        .set_index(["mixture_id", "investment"])
    )
    equilibrium_summary = metadata.join(regret_wide).reset_index()
    regret_columns = [
        "mean_deviation_regret__{}".format(strategy)
        for strategy in strategies
    ]
    equilibrium_summary["maximum_mean_deviation_regret"] = equilibrium_summary[
        regret_columns
    ].max(axis=1)
    equilibrium_summary["approximate_nash"] = (
        equilibrium_summary["maximum_mean_deviation_regret"] <= nash_tolerance
    )
    equilibrium_summary = equilibrium_summary.sort_values(
        ["approximate_nash", "maximum_mean_deviation_regret", "investment"],
        ascending=[False, True, True],
    )
    return deviation_summary, equilibrium_summary


def _parse_values(parser, raw_values, converter, description):
    try:
        values = [converter(value.strip()) for value in raw_values.split(",")]
    except ValueError:
        parser.error("{} must be comma-separated numbers".format(description))
    if not values:
        parser.error("{} must not be empty".format(description))
    return values


def _completed_evaluation_keys(raw_path, allocation_policy="joint"):
    if not raw_path.exists():
        return set()

    completed = set()
    with raw_path.open("r", newline="", encoding="utf-8") as raw_file:
        reader = csv.DictReader(raw_file)
        required = {
            "mixture_id",
            "seed",
            "investment",
            "mutant_strategy",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "resume CSV is missing required evaluation columns: {}".format(
                    ", ".join(sorted(required - set(reader.fieldnames or [])))
                )
            )
        observed_policies = set()
        for row in reader:
            observed_policies.add(row.get("allocation_policy") or "joint")
            completed.add(
                (
                    row["mixture_id"],
                    int(row["seed"]),
                    float(row["investment"]),
                    row["mutant_strategy"],
                )
            )
        if observed_policies and observed_policies != {allocation_policy}:
            raise ValueError(
                "resume CSV uses allocation policy {}; requested {}".format(
                    ", ".join(sorted(observed_policies)),
                    allocation_policy,
                )
            )
    return completed


def _evaluate_deviation(job):
    population, strategy_by_profile, luxury_policies = (
        _population_with_strategy_mix(job["base_population"], job["probe_mix"])
    )
    simulation = generate_data(
        noise=job["noisy"],
        csv=None,
        n_ticks=job["ticks"],
        population=population,
        strategy_name="equilibrium_probe",
        seed=job["seed"],
        verbose=False,
        investments=job["investments"],
        luxury_policy_by_profile=luxury_policies,
        allocation_policy=job["allocation_policy"],
    )
    metrics_by_investment = _strategy_metrics(
        simulation,
        population,
        strategy_by_profile,
    )
    realized_shares = {
        strategy: sum(
            population.counts[profile]
            for profile, assigned in strategy_by_profile.items()
            if assigned == strategy
        )
        / population.total_count
        for strategy in job["strategies"]
    }

    rows = []
    for investment in job["investments"]:
        strategy_metrics = metrics_by_investment[investment]
        resident_metrics = {
            metric: sum(
                job["resident_shares"][strategy]
                * strategy_metrics[strategy][metric]
                for strategy in job["strategies"]
                if job["resident_shares"][strategy] > 0
            )
            for metric in (
                "private_utility",
                "needs_satisfaction",
                "need_fulfillment",
            )
        }
        mutant_metrics = strategy_metrics[job["mutant_strategy"]]
        row = {
            "mixture_id": job["mixture_id"],
            "seed": job["seed"],
            "investment": investment,
            "mutant_strategy": job["mutant_strategy"],
            "allocation_policy": job["allocation_policy"],
            "probe_share": job["probe_share"],
            "mutant_private_utility": mutant_metrics["private_utility"],
            "resident_private_utility": resident_metrics["private_utility"],
            "deviation_regret": (
                mutant_metrics["private_utility"]
                - resident_metrics["private_utility"]
            ),
            "mutant_needs_satisfaction": mutant_metrics["needs_satisfaction"],
            "resident_needs_satisfaction": resident_metrics[
                "needs_satisfaction"
            ],
            "mutant_need_fulfillment": mutant_metrics["need_fulfillment"],
            "resident_need_fulfillment": resident_metrics["need_fulfillment"],
        }
        for strategy in job["strategies"]:
            row["baseline_share__{}".format(strategy)] = job[
                "resident_shares"
            ][strategy]
            row["probe_mix_share__{}".format(strategy)] = job["probe_mix"][
                strategy
            ]
            row["realized_share__{}".format(strategy)] = realized_shares[strategy]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Grid-search mixed strategy populations for approximate Nash equilibria."
    )
    parser.add_argument("--grid-step", type=float, default=0.25)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--investments", default="0.60")
    parser.add_argument("--strategies")
    parser.add_argument(
        "--allocation-policy",
        choices=(
            "joint",
            "needs_first_standardized_luxury",
            "needs_first_standardized_all_goods",
        ),
        default="joint",
        help="planner rule used for every strategy mix",
    )
    parser.add_argument("--nash-tolerance", type=float, default=0.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of equilibrium simulations to run concurrently",
    )
    parser.add_argument("--noisy", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an existing run in --output-dir",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if not np.isfinite(args.grid_step) or not 0 < args.grid_step <= 1:
        parser.error("--grid-step must be finite and in (0, 1]")
    grid_units = int(round(1 / args.grid_step))
    if not np.isclose(grid_units * args.grid_step, 1.0):
        parser.error("--grid-step must divide 1 evenly")
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    if not np.isfinite(args.nash_tolerance) or args.nash_tolerance < 0:
        parser.error("--nash-tolerance must be finite and non-negative")

    seeds = _parse_values(parser, args.seeds, int, "--seeds")
    investments = _parse_values(parser, args.investments, float, "--investments")
    if any(not np.isfinite(value) or value < 0 or value > 1 for value in investments):
        parser.error("each investment must be between zero and one")

    base_population = _load_strategy_population()
    definitions = _strategy_definitions(base_population)
    all_strategies = [name for name, _, _ in definitions]
    strategies = (
        [name.strip() for name in args.strategies.split(",")]
        if args.strategies
        else all_strategies
    )
    if not strategies or len(set(strategies)) != len(strategies):
        parser.error("--strategies must contain unique strategy names")
    unknown_strategies = set(strategies) - set(all_strategies)
    if unknown_strategies:
        parser.error(
            "unknown strategies: {}".format(", ".join(sorted(unknown_strategies)))
        )

    class_counts = set(base_population.counts.values())
    if len(class_counts) != 1 or next(iter(class_counts)) < 1:
        parser.error("equilibrium probes require equally sized, non-empty classes")
    probe_share = 1.0 / next(iter(class_counts))
    if any(not np.isfinite(value) for value in investments):
        parser.error("investments must be finite")

    compositions = list(_integer_compositions(grid_units, len(strategies)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "deviation_payoffs.csv"
    deviation_summary_path = output_dir / "deviation_payoff_summary.csv"
    equilibrium_path = output_dir / "equilibrium_grid_summary.csv"
    candidates_path = output_dir / "approximate_nash_candidates.csv"
    output_paths = (
        raw_path,
        deviation_summary_path,
        equilibrium_path,
        candidates_path,
    )
    if args.resume:
        if not raw_path.exists():
            parser.error(
                "--resume requires {} in {}".format(raw_path.name, output_dir)
            )
        try:
            completed_keys = _completed_evaluation_keys(
                raw_path,
                allocation_policy=args.allocation_policy,
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(
            "Resuming existing run in {} ({} rows found).".format(
                output_dir,
                len(completed_keys),
            ),
            flush=True,
        )
    elif any(path.exists() for path in output_paths):
        parser.error(
            "output files already exist in {}; choose a new --output-dir".format(
                output_dir
            )
        )
        completed_keys = set()
    else:
        completed_keys = set()

    share_columns = [
        "baseline_share__{}".format(strategy)
        for strategy in strategies
    ] + [
        "probe_mix_share__{}".format(strategy)
        for strategy in strategies
    ] + [
        "realized_share__{}".format(strategy)
        for strategy in strategies
    ]
    fieldnames = [
        "mixture_id",
        "seed",
        "investment",
        "mutant_strategy",
        "allocation_policy",
        "probe_share",
        "mutant_private_utility",
        "resident_private_utility",
        "deviation_regret",
        "mutant_needs_satisfaction",
        "resident_needs_satisfaction",
        "mutant_need_fulfillment",
        "resident_need_fulfillment",
    ] + share_columns
    evaluations = len(compositions) * len(strategies) * len(seeds)
    print(
        "Running {} resident mixes x {} unilateral probes x {} seeds x {} "
        "investments ({} ticks each).".format(
            len(compositions),
            len(strategies),
            len(seeds),
            len(investments),
            args.ticks,
        ),
        flush=True,
    )

    jobs = []
    for mixture_index, units in enumerate(compositions, start=1):
        resident_shares = {
            strategy: units[index] / grid_units
            for index, strategy in enumerate(strategies)
        }
        mixture_id = "mix-{:04d}".format(mixture_index)
        for mutant_strategy in strategies:
            probe_mix = _deviation_mix(
                resident_shares,
                mutant_strategy,
                probe_share,
            )
            for seed in seeds:
                missing_investments = [
                    investment
                    for investment in investments
                    if (
                        mixture_id,
                        seed,
                        float(investment),
                        mutant_strategy,
                    )
                    not in completed_keys
                ]
                if missing_investments:
                    jobs.append(
                        {
                            "base_population": base_population,
                            "strategies": strategies,
                            "resident_shares": resident_shares,
                            "probe_mix": probe_mix,
                            "mixture_id": mixture_id,
                            "mutant_strategy": mutant_strategy,
                            "seed": seed,
                            "investments": tuple(missing_investments),
                            "probe_share": probe_share,
                            "ticks": args.ticks,
                            "noisy": args.noisy,
                            "allocation_policy": args.allocation_policy,
                        }
                    )

    raw_mode = "a" if args.resume else "w"
    output_fieldnames = fieldnames
    if args.resume:
        with raw_path.open("r", newline="", encoding="utf-8") as raw_file:
            output_fieldnames = csv.DictReader(raw_file).fieldnames or fieldnames
    with raw_path.open(raw_mode, newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=output_fieldnames,
            extrasaction="ignore",
        )
        if not args.resume:
            writer.writeheader()
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for completed, (job, rows) in enumerate(
                zip(jobs, executor.map(_evaluate_deviation, jobs)),
                start=1,
            ):
                for row in rows:
                    writer.writerow(row)
                output_file.flush()
                print(
                    "[{}/{}] {} mutant={} seed={}".format(
                        completed,
                        evaluations,
                        job["mixture_id"],
                        job["mutant_strategy"],
                        job["seed"],
                    ),
                    flush=True,
                )

    raw_results = pd.read_csv(raw_path)
    deviation_summary, equilibrium_summary = _summarize_deviations(
        raw_results,
        strategies,
        args.nash_tolerance,
    )
    deviation_summary.to_csv(deviation_summary_path, index=False)
    equilibrium_summary.to_csv(equilibrium_path, index=False)
    equilibrium_summary.loc[equilibrium_summary["approximate_nash"]].to_csv(
        candidates_path,
        index=False,
    )
    print("Deviation payoffs: {}".format(raw_path))
    print("Deviation summary: {}".format(deviation_summary_path))
    print("Grid equilibrium summary: {}".format(equilibrium_path))
    print("Approximate Nash candidates: {}".format(candidates_path))
    print(
        "Found {} approximate Nash candidate(s) at tolerance {}.".format(
            int(equilibrium_summary["approximate_nash"].sum()),
            args.nash_tolerance,
        )
    )


if __name__ == "__main__":
    main()
