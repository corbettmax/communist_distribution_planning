import numpy as np
np.set_printoptions(formatter={"float": "{: 0.3f}".format})
import pandas as pd
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os

from planning.population import CitizenPopulation
from planning.population import truthful_demand_strategy
from planning.coefficients import get_io_approximations
from planning.core import (
    _INITIAL_LUXURY_REQUEST_RATE,
    _LUXURY_REQUEST_RATE_STEP,
    _RESOURCE_FEASIBILITY_TOLERANCE,
    _advance_luxury_wants,
    _luxury_request_fulfilled,
    _need_fulfillment_growth,
    _need_growth_threshold_met,
    _next_luxury_request_rate,
    _solve_for_allocation,
    full_matrix,
    get_coeff_matrix,
    plan_tick,
    solve,
    solve_eq,
)

_INVESTMENT_LEVELS = (0.51, 0.52, 0.55, 0.60)


def _run_strategy_experiment(run):
    return generate_data(
        noise=run["noise"],
        csv=None,
        n_ticks=run["n_ticks"],
        population=run["population"],
        strategy_name=run["strategy_name"],
        luxury_policy=run["luxury_policy"],
        seed=run["seed"],
        verbose=False,
        investments=run["investments"],
        allocation_policy=run["allocation_policy"],
    )


def _private_need_fulfillment(minimum_needs, received):
    minimum_needs = np.asarray(minimum_needs, dtype=float)
    received = np.asarray(received, dtype=float)
    positive_needs = minimum_needs > 0
    if not np.any(positive_needs):
        return 1.0
    return float(
        np.min(
            np.minimum(received[positive_needs], minimum_needs[positive_needs])
            / minimum_needs[positive_needs]
        )
    )


def _need_progress_for_strategy(
    strategy_name,
    reported_need_fulfillment,
    private_need_fulfillment,
    private_needs_met,
):
    if strategy_name is not None:
        return private_need_fulfillment, private_needs_met
    return reported_need_fulfillment, reported_need_fulfillment >= 1 - 1e-8


def _load_strategy_population():
    demand_df = pd.read_csv("data/village/strategy_profiles.csv")
    population_size_per_class = 65
    counts = {
        profile: population_size_per_class
        for profile in demand_df["Name"]
    }
    return CitizenPopulation.from_dataframe(
        demand_df,
        counts=counts,
        luxury_max_wants_df=pd.read_csv(
            "data/village/strategy_luxury_profiles.csv"
        ),
        minimum_needs_df=demand_df,
        utility_values_df=pd.read_csv(
            "data/village/strategy_utility_values.csv"
        ),
        unmet_needs_utility=-1,
    )


def _strategy_definitions(population):
    raw_good_index = population.goods.index("Raw Good")

    def emphasize_raw_good(_profile, needs):
        reported = needs.copy()
        reported[raw_good_index] *= 1.2
        return reported

    def underreport_raw_good(_profile, needs):
        reported = needs.copy()
        reported[raw_good_index] *= 0.9
        return reported

    def utility_weighted_report(profile, needs):
        values = population.utility_values[profile]
        maximum = float(values.max())
        if maximum == 0:
            return needs.copy()
        return needs * (1 + 0.1 * values / maximum)

    return [
        ("truthful", truthful_demand_strategy, "maximum"),
        ("inflate_all_10pct", lambda _profile, needs: needs * 1.1, "maximum"),
        ("inflate_all_20pct", lambda _profile, needs: needs * 1.2, "maximum"),
        ("emphasize_raw_good_20pct", emphasize_raw_good, "adaptive"),
        ("inflate_all_10pct_adaptive", lambda _profile, needs: needs * 1.1, "adaptive"),
        ("inflate_all_20pct_adaptive", lambda _profile, needs: needs * 1.2, "adaptive"),
        ("emphasize_raw_good_20pct_adaptive", emphasize_raw_good, "adaptive"),
        ("underreport_raw_good_10pct", underreport_raw_good, "adaptive"),
        ("utility_weighted_report", utility_weighted_report, "adaptive"),
        ("adaptive_truthful", truthful_demand_strategy, "adaptive"),
    ]


def _population_with_strategy(base_population, strategy):
    return CitizenPopulation(
        goods=base_population.goods,
        demand_vectors=base_population.demands_for_strategy(strategy),
        counts=base_population.counts,
        luxury_max_wants=base_population.luxury_max_wants,
        minimum_needs=base_population.minimum_needs,
        utility_values=base_population.utility_values,
        unmet_needs_utility=base_population.unmet_needs_utility,
    )


def _population_with_strategy_mix(base_population, strategy_shares):
    strategies = {
        name: (strategy, luxury_policy)
        for name, strategy, luxury_policy in _strategy_definitions(base_population)
    }
    if not strategy_shares:
        raise ValueError("strategy shares must not be empty")

    shares = {}
    for name, share in strategy_shares.items():
        if name not in strategies:
            raise ValueError("unknown strategy {!r}".format(name))
        try:
            share = float(share)
        except (TypeError, ValueError):
            raise ValueError("strategy shares must be finite numbers")
        if not np.isfinite(share) or share < 0:
            raise ValueError("strategy shares must be finite and non-negative")
        shares[name] = share
    if not np.isclose(sum(shares.values()), 1.0):
        raise ValueError("strategy shares must sum to 1")
    total_share = sum(shares.values())
    shares = {
        name: share / total_share
        for name, share in shares.items()
    }

    strategy_names = [name for name, share in shares.items() if share > 0]
    weights = np.asarray([shares[name] for name in strategy_names], dtype=float)
    demand_vectors = {}
    counts = {}
    luxury_max_wants = {}
    minimum_needs = {}
    utility_values = {}
    strategy_by_profile = {}
    luxury_policy_by_profile = {}

    for profile_index, profile in enumerate(base_population.demand_vectors):
        population_count = base_population.counts[profile]
        exact_counts = weights * population_count
        profile_counts = np.floor(exact_counts).astype(int)
        remainder = population_count - int(profile_counts.sum())
        tie_order = sorted(
            range(len(strategy_names)),
            key=lambda index: (
                -(exact_counts[index] - profile_counts[index]),
                (index - profile_index) % len(strategy_names),
            ),
        )
        for index in tie_order[:remainder]:
            profile_counts[index] += 1

        for index, strategy_name in enumerate(strategy_names):
            count = int(profile_counts[index])
            if count == 0:
                continue
            mixed_profile = "{}::{}".format(profile, strategy_name)
            strategy, luxury_policy = strategies[strategy_name]
            needs = base_population.minimum_needs[profile]
            demand_vectors[mixed_profile] = strategy(profile, needs.copy())
            counts[mixed_profile] = count
            luxury_max_wants[mixed_profile] = (
                base_population.luxury_max_wants[profile]
            )
            minimum_needs[mixed_profile] = needs
            utility_values[mixed_profile] = base_population.utility_values[profile]
            strategy_by_profile[mixed_profile] = strategy_name
            luxury_policy_by_profile[mixed_profile] = luxury_policy

    population = CitizenPopulation(
        goods=base_population.goods,
        demand_vectors=demand_vectors,
        counts=counts,
        luxury_max_wants=luxury_max_wants,
        minimum_needs=minimum_needs,
        utility_values=utility_values,
        unmet_needs_utility=base_population.unmet_needs_utility,
    )
    return population, strategy_by_profile, luxury_policy_by_profile


def generate_strategy_data(
    noise,
    csv,
    n_ticks=1000,
    seed=0,
    investments=_INVESTMENT_LEVELS,
    allocation_policy="joint",
    workers=1,
):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    base_population = _load_strategy_population()
    runs = []

    for strategy_name, strategy, luxury_policy in _strategy_definitions(
        base_population
    ):
        print("Running strategy: {}".format(strategy_name))
        population = _population_with_strategy(base_population, strategy)
        runs.append(
            {
                "noise": noise,
                "n_ticks": n_ticks,
                "population": population,
                "strategy_name": strategy_name,
                "luxury_policy": luxury_policy,
                "seed": seed,
                "investments": investments,
                "allocation_policy": allocation_policy,
            }
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        strategy_runs = list(executor.map(_run_strategy_experiment, runs))
    results = pd.concat(strategy_runs, ignore_index=True)
    results.to_csv(csv, index=False)
    summary = results.groupby(["strategy", "investment"]).agg(
        mean_private_utility_per_citizen=(
            "private_utility_mean_per_citizen",
            "mean",
        ),
        mean_private_needs_satisfaction=(
            "private_needs_satisfaction_rate",
            "mean",
        ),
        mean_private_need_fulfillment=(
            "private_need_fulfillment_mean_per_citizen",
            "mean",
        ),
        final_private_utility_per_citizen=(
            "private_utility_mean_per_citizen",
            "last",
        ),
        final_private_needs_satisfaction=(
            "private_needs_satisfaction_rate",
            "last",
        ),
        final_private_need_fulfillment=(
            "private_need_fulfillment_mean_per_citizen",
            "last",
        ),
        worst_tick_private_needs_satisfaction=(
            "private_needs_satisfaction_rate",
            "min",
        ),
        mean_unmet_citizens_per_tick=("private_unmet_citizens", "mean"),
        mean_luxury_fulfillment_rate=(
            "luxury_fulfillment_rate__citizen_weighted_mean",
            "mean",
        ),
        total_luxury_requested=(
            "luxury_requested_total__Luxury Good",
            "sum",
        ),
        total_luxury_fulfilled=(
            "luxury_fulfilled_total__Luxury Good",
            "sum",
        ),
        total_raw_good_produced=("produced_total__Raw Good", "sum"),
        total_industrial_good_produced=("produced_total__Industrial Good", "sum"),
        final_reported_need_fulfillment=("reported_need_fulfillment", "last"),
    ).reset_index()
    grouping = ["strategy", "investment"]
    first_private_completion = (
        results.loc[results["private_needs_satisfaction_rate"] >= 1.0]
        .groupby(grouping)["tick"]
        .min()
        .rename("first_full_private_needs_tick")
        .reset_index()
    )
    first_reported_completion = (
        results.loc[results["reported_need_fulfillment"] >= 0.999]
        .groupby(grouping)["tick"]
        .min()
        .rename("first_reported_needs_completion_tick")
        .reset_index()
    )
    summary = summary.merge(first_private_completion, on=grouping, how="left")
    summary = summary.merge(first_reported_completion, on=grouping, how="left")
    summary_path = os.path.splitext(csv)[0] + "-summary.csv"
    summary.sort_values(
        [
            "investment",
            "mean_private_needs_satisfaction",
            "mean_private_need_fulfillment",
            "mean_private_utility_per_citizen",
        ],
        ascending=[True, False, False, False],
    ).to_csv(summary_path, index=False)
    print("Strategy results: {}".format(csv))
    print("Strategy summary: {}".format(summary_path))
    return results, summary


def generate_mixed_strategy_data(
    noise,
    csv,
    strategy_shares,
    n_ticks=1000,
    seed=0,
    investments=_INVESTMENT_LEVELS,
    allocation_policy="joint",
):
    base_population = _load_strategy_population()
    population, strategy_by_profile, luxury_policy_by_profile = (
        _population_with_strategy_mix(base_population, strategy_shares)
    )
    strategy_counts = {
        name: sum(
            population.counts[profile]
            for profile, assigned_strategy in strategy_by_profile.items()
            if assigned_strategy == name
        )
        for name in dict.fromkeys(strategy_by_profile.values())
    }
    composition = ", ".join(
        "{}={:.6g}".format(name, count / population.total_count)
        for name, count in strategy_counts.items()
    )
    print("Running mixed strategy population: {}".format(composition))
    results = generate_data(
        noise=noise,
        csv=None,
        n_ticks=n_ticks,
        population=population,
        strategy_name="mixed",
        seed=seed,
        verbose=False,
        investments=investments,
        luxury_policy_by_profile=luxury_policy_by_profile,
        allocation_policy=allocation_policy,
    )
    results["strategy_composition"] = composition
    strategy_metric_columns = []
    profiles_by_strategy = {}
    for profile, strategy_name in strategy_by_profile.items():
        profiles_by_strategy.setdefault(strategy_name, []).append(profile)
    for strategy_name, profiles in profiles_by_strategy.items():
        strategy_count = sum(population.counts[profile] for profile in profiles)
        metrics = (
            (
                "private_utility_mean_per_citizen",
                "private_utility__{}",
            ),
            (
                "private_needs_satisfaction_rate",
                "private_needs_met__{}",
            ),
            (
                "private_need_fulfillment_mean_per_citizen",
                "private_need_fulfillment__{}",
            ),
        )
        for metric, profile_column in metrics:
            column = "{}__strategy__{}".format(metric, strategy_name)
            results[column] = sum(
                results[profile_column.format(profile)].astype(float)
                * population.counts[profile]
                for profile in profiles
            ) / strategy_count
            strategy_metric_columns.append(column)
        unmet_column = "private_unmet_citizens__strategy__{}".format(strategy_name)
        results[unmet_column] = strategy_count * (
            1
            - results[
                "private_needs_satisfaction_rate__strategy__{}".format(
                    strategy_name
                )
            ]
        )
        strategy_metric_columns.append(unmet_column)
    results.to_csv(csv, index=False)

    grouping = ["strategy_composition", "investment"]
    summary = results.groupby(grouping).agg(
        mean_private_utility_per_citizen=(
            "private_utility_mean_per_citizen",
            "mean",
        ),
        mean_private_needs_satisfaction=(
            "private_needs_satisfaction_rate",
            "mean",
        ),
        mean_private_need_fulfillment=(
            "private_need_fulfillment_mean_per_citizen",
            "mean",
        ),
        final_private_utility_per_citizen=(
            "private_utility_mean_per_citizen",
            "last",
        ),
        final_private_needs_satisfaction=(
            "private_needs_satisfaction_rate",
            "last",
        ),
        final_private_need_fulfillment=(
            "private_need_fulfillment_mean_per_citizen",
            "last",
        ),
        worst_tick_private_needs_satisfaction=(
            "private_needs_satisfaction_rate",
            "min",
        ),
        mean_unmet_citizens_per_tick=("private_unmet_citizens", "mean"),
        mean_luxury_fulfillment_rate=(
            "luxury_fulfillment_rate__citizen_weighted_mean",
            "mean",
        ),
        total_luxury_requested=("luxury_requested_total__Luxury Good", "sum"),
        total_luxury_fulfilled=("luxury_fulfilled_total__Luxury Good", "sum"),
        total_raw_good_produced=("produced_total__Raw Good", "sum"),
        total_industrial_good_produced=(
            "produced_total__Industrial Good",
            "sum",
        ),
        final_reported_need_fulfillment=("reported_need_fulfillment", "last"),
    ).reset_index()
    for column in strategy_metric_columns:
        strategy_summary = (
            results.groupby(grouping)[column]
            .agg(["mean", "last"])
            .reset_index()
            .rename(
                columns={
                    "mean": "mean_{}".format(column),
                    "last": "final_{}".format(column),
                }
            )
        )
        summary = summary.merge(strategy_summary, on=grouping, how="left")
    first_full_needs = (
        results.loc[results["private_needs_satisfaction_rate"] >= 1.0]
        .groupby(grouping)["tick"]
        .min()
        .rename("first_full_private_needs_tick")
        .reset_index()
    )
    summary = summary.merge(first_full_needs, on=grouping, how="left")
    summary_path = os.path.splitext(csv)[0] + "-summary.csv"
    summary.to_csv(summary_path, index=False)
    print("Mixed strategy results: {}".format(csv))
    print("Mixed strategy summary: {}".format(summary_path))
    return results, summary


def generate_data(
    noise,
    csv,
    n_ticks=1000,
    population=None,
    strategy_name=None,
    luxury_policy="adaptive",
    seed=None,
    verbose=True,
    investments=_INVESTMENT_LEVELS,
    luxury_policy_by_profile=None,
    allocation_policy="joint",
):
    if n_ticks < 1:
        raise ValueError("n_ticks must be a positive integer")
    if luxury_policy not in ("adaptive", "maximum"):
        raise ValueError("luxury_policy must be 'adaptive' or 'maximum'")
    if not investments or any(
        not np.isfinite(investment) or investment < 0 or investment > 1
        for investment in investments
    ):
        raise ValueError("investments must contain values between zero and one")
    rng = np.random if seed is None else np.random.RandomState(seed)

    production_df = pd.read_csv("data/village/production.csv")
    if population is None:
        demand_df = pd.read_csv("data/village/profiles.csv")
        luxury_max_wants_df = pd.read_csv("data/village/luxury_profiles.csv")
        population = CitizenPopulation.from_dataframe(
            demand_df,
            counts={"Profile 1": 800, "Profile 2": 500},
            luxury_max_wants_df=luxury_max_wants_df,
        )
    if luxury_policy_by_profile is None:
        luxury_policy_by_profile = {
            name: luxury_policy for name in population.demand_vectors
        }
    if set(luxury_policy_by_profile) != set(population.demand_vectors):
        raise ValueError("luxury policies must match the population profiles")
    if any(
        policy not in ("adaptive", "maximum")
        for policy in luxury_policy_by_profile.values()
    ):
        raise ValueError("luxury policies must be 'adaptive' or 'maximum'")

    n_production_items = len(production_df)

    a, b = get_io_approximations()
    io_coeff_functions = [(1, 1, a), (1, 1, b)]

    luxury_want_steps = (
        {name: 0.005 for name in population.demand_vectors}
        if strategy_name is not None
        else {"Profile 1": 0.005, "Profile 2": 0.01}
    )
    if set(luxury_want_steps) != set(population.demand_vectors):
        raise ValueError("luxury-want steps must match the population profiles")

    records = []

    for investment in investments:
        population.reset_luxury_fulfillment_totals()
        humanity = 0
        luxury_wants = {
            name: (
                population.luxury_max_wants[name].copy()
                if luxury_policy_by_profile[name] == "maximum"
                else np.zeros(len(population.goods))
            )
            for name in population.demand_vectors
        }
        luxury_request_rates = {
            name: (
                1.0
                if luxury_policy_by_profile[name] == "maximum"
                else _INITIAL_LUXURY_REQUEST_RATE
            )
            for name in population.demand_vectors
        }
        latent_luxury_wants = {
            name: luxury_wants[name].copy()
            for name in population.demand_vectors
        }
        previous_need_fulfillment = {
            name: None for name in population.demand_vectors
        }
        luxury_fulfillment_history = {
            name: [] for name in population.demand_vectors
        }
        want_increase_ticks = {name: 0 for name in population.demand_vectors}
        want_decrease_ticks = {name: 0 for name in population.demand_vectors}
        ticks_with_any_increase = 0
        ticks_with_any_decrease = 0
        total_inventory = np.zeros(shape=n_production_items)
        production_names = list(production_df["Type"])
        initial_inventory = {
            "Raw Good": 2,
            "Industrial Good": 5,
            "Raw Good B": 100000,
            "Luxury Good": 100000,
            "Luxury Industry Good": 100000,
            "Lb(Raw Good)": 100000,
            "Lb(Industrial Good)": 700000,
            "Lb(Raw Good B)": 700000,
            "Lb(Luxury Good)": 700000,
            "Lb(Luxury Industry Good)": 700000,
        }
        for name, amount in initial_inventory.items():
            if name in production_names:
                total_inventory[production_names.index(name)] = amount

        for i in range(n_ticks):
            if humanity > 0.999 and strategy_name is None:
                continue
            x, y, y_hat, humanity, received, utilities, adjusted_wants = plan_tick(
                production_df,
                population,
                total_inventory,
                io_coeff_functions,
                luxury_wants,
                luxury_request_rates,
                allocation_policy,
            )

            luxury_consumed = sum( received.loc[received["Name"] == profile, "Luxury Good"].iloc[0]
                * population.counts[profile]
                for profile in population.demand_vectors)

            
            total_inventory[production_names.index("Luxury Good")] += (x[production_names.index("Luxury Good")] - luxury_consumed)
            luxury_industry_per_luxury_good = float(production_df.loc[production_df["Type"] == "Luxury Good","Luxury Industry Good",].iloc[0])
            total_inventory[production_names.index("Luxury Industry Good")] += (x[production_names.index("Luxury Industry Good")] - luxury_industry_per_luxury_good* x[production_names.index("Luxury Good")])
            total_inventory[1] += x[1]
            total_inventory[0] -= x[0] * (1 - investment)
            total_inventory[0] += x[0] * investment

            if (noise):
                if rng.random() < 0.1:
                    total_inventory[1] = total_inventory[1] * 0.8
                    total_inventory[0] = total_inventory[0] * 0.8

            record = {
                "tick": i,
                r"$\mathcal{EG}_p$": humanity,
                "investment": investment,
            }
            if strategy_name is not None:
                record["strategy"] = strategy_name
                record["reported_need_fulfillment"] = humanity
                for good in population.goods:
                    record["produced_total__{}".format(good)] = float(
                        x[production_names.index(good)]
                    )
            total_requested = np.zeros(len(population.goods))
            total_fulfilled = np.zeros(len(population.goods))
            profile_luxury_fulfillment_rates = {}
            next_wants = {}
            increased_this_tick = False
            decreased_this_tick = False
            private_utility_total = 0.0
            private_needs_met_citizens = 0
            private_need_fulfillment_total = 0.0

            for profile in population.demand_vectors:
                count = population.counts[profile]
                request_rate = luxury_request_rates[profile]
                requested = adjusted_wants.loc[
                    adjusted_wants["Name"] == profile,
                    list(population.goods),
                ].iloc[0].to_numpy(dtype="double")
                needs = population.demand_vectors[profile]
                profile_received = received.loc[
                    received["Name"] == profile, list(population.goods)
                ].iloc[0].to_numpy(dtype="double")
                private_needs_met = bool(
                    np.all(profile_received >= population.minimum_needs[profile])
                )
                private_need_fulfillment = _private_need_fulfillment(
                    population.minimum_needs[profile],
                    profile_received,
                )
                if strategy_name is not None:
                    private_utility = population.individual_utility(
                        profile,
                        profile_received,
                    )
                    record["private_utility__{}".format(profile)] = private_utility
                    record["private_needs_met__{}".format(profile)] = private_needs_met
                    record[
                        "private_need_fulfillment__{}".format(profile)
                    ] = private_need_fulfillment
                    record[
                        "reported_need_fulfillment__{}".format(profile)
                    ] = utilities[profile][0]
                    private_utility_total += (
                        private_utility * population.counts[profile]
                    )
                    private_need_fulfillment_total += (
                        private_need_fulfillment * population.counts[profile]
                    )
                    if private_needs_met:
                        private_needs_met_citizens += population.counts[profile]

                fulfilled = np.minimum(
                    np.maximum(profile_received - needs, 0),
                    requested,
                )
                requested_goods = requested > 0
                profile_fulfillment_rate = (
                    float(
                        np.mean(
                            fulfilled[requested_goods] / requested[requested_goods]
                        )
                    )
                    if count > 0 and np.any(requested_goods)
                    else np.nan
                )
                profile_luxury_fulfillment_rates[profile] = (
                    profile_fulfillment_rate
                )
                record[
                    "luxury_fulfillment_rate__profile__{}".format(profile)
                ] = profile_fulfillment_rate
                population.record_luxury_fulfillment(profile, fulfilled)
                need_progress, baseline_needs_fulfilled = (
                    _need_progress_for_strategy(
                        strategy_name,
                        utilities[profile][0],
                        private_need_fulfillment,
                        private_needs_met,
                    )
                )
                luxury_request_active = bool(np.any(luxury_wants[profile] > 0))
                luxury_request_fulfilled = _luxury_request_fulfilled(
                    requested,
                    fulfilled,
                    baseline_needs_fulfilled,
                    luxury_request_active,
                )
                previous_fulfillment = previous_need_fulfillment[profile]
                fulfillment_growth = _need_fulfillment_growth(
                    need_progress,
                    previous_fulfillment,
                )
                threshold_met = _need_growth_threshold_met(
                    need_progress,
                    previous_fulfillment,
                )
                record["baseline_need_fulfillment__{}".format(profile)] = (
                    need_progress
                )
                record["need_fulfillment_growth__{}".format(profile)] = (
                    fulfillment_growth if fulfillment_growth is not None else np.nan
                )
                record["luxury_threshold_met__{}".format(profile)] = threshold_met
                record["luxury_request_active__{}".format(profile)] = (
                    luxury_request_active
                )
                record["luxury_request_rate__{}".format(profile)] = request_rate
                next_request_rate = (
                    request_rate
                    if luxury_policy_by_profile[profile] == "maximum"
                    else _next_luxury_request_rate(
                        request_rate,
                        luxury_request_active,
                        luxury_request_fulfilled,
                    )
                )
                record["luxury_request_rate_next__{}".format(profile)] = (
                    next_request_rate
                )
                luxury_request_rates[profile] = next_request_rate
                for good_index, good in enumerate(population.goods):
                    record[
                        "baseline_need_per_citizen__{}__{}".format(profile, good)
                    ] = needs[good_index]
                    record[
                        "baseline_need_total__{}__{}".format(profile, good)
                    ] = needs[good_index] * count
                    if strategy_name is not None:
                        record[
                            "private_minimum_need_per_citizen__{}__{}".format(
                                profile,
                                good,
                            )
                        ] = population.minimum_needs[profile][good_index]
                record["luxury_request_fully_fulfilled__{}".format(profile)] = (
                    luxury_request_fulfilled
                )
                step = np.where(
                    population.luxury_max_wants[profile] > 0,
                    luxury_want_steps[profile],
                    0,
                )
                luxury_fulfillment_history[profile].append(
                    luxury_request_fulfilled
                )
                if len(luxury_fulfillment_history[profile]) > 2:
                    luxury_fulfillment_history[profile].pop(0)
                fulfilled_last_two = (
                    len(luxury_fulfillment_history[profile]) == 2
                    and all(luxury_fulfillment_history[profile])
                )
                if luxury_policy_by_profile[profile] == "maximum":
                    latent_luxury_wants[profile] = (
                        population.luxury_max_wants[profile].copy()
                    )
                    next_wants[profile] = population.luxury_max_wants[profile].copy()
                    direction = "hold"
                else:
                    (
                        latent_luxury_wants[profile],
                        next_wants[profile],
                        direction,
                    ) = _advance_luxury_wants(
                        latent_luxury_wants[profile],
                        population.luxury_max_wants[profile],
                        step,
                        threshold_met,
                        fulfilled_last_two,
                    )
                previous_need_fulfillment[profile] = need_progress

                if direction == "increase":
                    want_increase_ticks[profile] += 1
                    increased_this_tick = True
                elif direction == "decrease":
                    want_decrease_ticks[profile] += 1
                    decreased_this_tick = True

                record["wants_change_next_tick__{}".format(profile)] = direction
                record["citizens_wants_increased__{}".format(profile)] = (
                    count if direction == "increase" else 0
                )
                record["citizens_wants_decreased__{}".format(profile)] = (
                    count if direction == "decrease" else 0
                )
                record["wants_increase_ticks__{}".format(profile)] = (
                    want_increase_ticks[profile]
                )
                record["wants_decrease_ticks__{}".format(profile)] = (
                    want_decrease_ticks[profile]
                )

                for good_index, good in enumerate(population.goods):
                    requested_total = requested[good_index] * count
                    fulfilled_total = fulfilled[good_index] * count
                    total_requested[good_index] += requested_total
                    total_fulfilled[good_index] += fulfilled_total
                    record[
                        "luxury_requested_per_citizen__{}__{}".format(profile, good)
                    ] = requested[good_index]
                    record[
                        "luxury_fulfilled_per_citizen__{}__{}".format(profile, good)
                    ] = fulfilled[good_index]
                    record[
                        "luxury_requested_total__{}__{}".format(profile, good)
                    ] = requested_total
                    record[
                        "luxury_fulfilled_total__{}__{}".format(profile, good)
                    ] = fulfilled_total
                    record[
                        "luxury_fulfilled_cumulative__{}__{}".format(profile, good)
                    ] = population.total_luxuries_fulfilled[profile][good_index]
                    record[
                        "luxury_fulfillment_rate__{}__{}".format(profile, good)
                    ] = (
                        fulfilled[good_index] / requested[good_index]
                        if requested[good_index] > 0
                        else 1.0
                    )

            if increased_this_tick:
                ticks_with_any_increase += 1
            if decreased_this_tick:
                ticks_with_any_decrease += 1
            record["citizens_wants_increased__total"] = sum(
                record["citizens_wants_increased__{}".format(profile)]
                for profile in population.demand_vectors
            )
            record["citizens_wants_decreased__total"] = sum(
                record["citizens_wants_decreased__{}".format(profile)]
                for profile in population.demand_vectors
            )
            record["ticks_with_any_want_increase"] = ticks_with_any_increase
            record["ticks_with_any_want_decrease"] = ticks_with_any_decrease
            for good_index, good in enumerate(population.goods):
                requested_total = total_requested[good_index]
                fulfilled_total = total_fulfilled[good_index]
                record["luxury_requested_total__{}".format(good)] = requested_total
                record["luxury_fulfilled_total__{}".format(good)] = fulfilled_total
                record["luxury_fulfillment_rate__total__{}".format(good)] = (
                    fulfilled_total / requested_total if requested_total > 0 else 1.0
                )

            profiles_with_requests = [
                (profile, rate)
                for profile, rate in profile_luxury_fulfillment_rates.items()
                if np.isfinite(rate)
            ]
            if profiles_with_requests:
                profile_rates = np.asarray(
                    [rate for _, rate in profiles_with_requests],
                    dtype="double",
                )
                profile_counts = np.asarray(
                    [
                        population.counts[profile]
                        for profile, _ in profiles_with_requests
                    ],
                    dtype="double",
                )
                record["luxury_fulfillment_rate__citizen_weighted_mean"] = float(
                    np.average(profile_rates, weights=profile_counts)
                )
                record["luxury_fulfillment_rate__minimum_profile"] = float(
                    profile_rates.min()
                )
            else:
                record["luxury_fulfillment_rate__citizen_weighted_mean"] = np.nan
                record["luxury_fulfillment_rate__minimum_profile"] = np.nan

            if strategy_name is not None:
                record["private_utility_mean_per_citizen"] = (
                    private_utility_total / population.total_count
                )
                record["private_needs_satisfaction_rate"] = (
                    private_needs_met_citizens / population.total_count
                )
                record["private_need_fulfillment_mean_per_citizen"] = (
                    private_need_fulfillment_total / population.total_count
                )
                record["private_unmet_citizens"] = (
                    population.total_count - private_needs_met_citizens
                )

            luxury_wants = next_wants
            records.append(record)
            if verbose:
                print(i, investment, humanity)

    df = pd.DataFrame(records)
    if csv is not None:
        df.to_csv(csv)
    return df


def main():
    parser = ArgumentParser()
    parser.add_argument("-noisy", "--noisy", action="store_true")
    strategy_modes = parser.add_mutually_exclusive_group()
    strategy_modes.add_argument("--strategy-tests", action="store_true")
    strategy_modes.add_argument("--mixed-strategy-tests", action="store_true")
    parser.add_argument(
        "--strategy-mix",
        action="append",
        metavar="NAME=SHARE",
        help="strategy fraction for a mixed run; repeat to add strategies",
    )
    parser.add_argument("--ticks", type=int, default=1000)
    parser.add_argument("--output")
    parser.add_argument(
        "--allocation-policy",
        choices=(
            "joint",
            "needs_first_standardized_luxury",
            "needs_first_standardized_all_goods",
        ),
        default="joint",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of strategy experiments to run concurrently",
    )
    parser.add_argument(
        "--investment",
        type=float,
        action="append",
        dest="investments",
        help="investment level to run; repeat to select multiple levels",
    )

    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if args.workers > 1 and not args.strategy_tests:
        parser.error("--workers is currently supported only with --strategy-tests")
    investments = args.investments or _INVESTMENT_LEVELS
    if args.strategy_tests:
        output = args.output or (
            "./output/results/strategy-tests-noise.csv"
            if args.noisy
            else "./output/results/strategy-tests.csv"
        )
        generate_strategy_data(
            noise=args.noisy,
            csv=output,
            n_ticks=args.ticks,
            seed=0 if args.seed is None else args.seed,
            investments=investments,
            allocation_policy=args.allocation_policy,
            workers=args.workers,
        )
    elif args.mixed_strategy_tests:
        if not args.strategy_mix:
            parser.error("--mixed-strategy-tests requires at least one --strategy-mix")
        strategy_shares = {}
        for item in args.strategy_mix:
            name, separator, raw_share = item.partition("=")
            if not separator or not name:
                parser.error("--strategy-mix must use NAME=SHARE")
            if name in strategy_shares:
                parser.error("strategy {!r} was specified more than once".format(name))
            try:
                strategy_shares[name] = float(raw_share)
            except ValueError:
                parser.error("strategy share {!r} is not a number".format(raw_share))
        output = args.output or (
            "./output/results/mixed-strategy-tests-noise.csv"
            if args.noisy
            else "./output/results/mixed-strategy-tests.csv"
        )
        generate_mixed_strategy_data(
            noise=args.noisy,
            csv=output,
            strategy_shares=strategy_shares,
            n_ticks=args.ticks,
            seed=0 if args.seed is None else args.seed,
            investments=investments,
            allocation_policy=args.allocation_policy,
        )
    else:
        output = args.output or (
            "./output/results/selviaria-noise.csv"
            if args.noisy
            else "./output/results/selviaria.csv"
        )
        generate_data(
            args.noisy,
            csv=output,
            n_ticks=args.ticks,
            seed=args.seed if args.noisy else None,
            investments=investments,
            allocation_policy=args.allocation_policy,
        )


if __name__ == "__main__":
    main()
