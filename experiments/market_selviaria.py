"""Compare the baseline planner with a one-good equal-income luxury market."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import io
import os
import tempfile

import numpy as np
import pandas as pd

from planning.coefficients import get_io_approximations
from planning.population import CitizenPopulation
from planning.core import (
    _advance_luxury_wants,
    _luxury_request_fulfilled,
    _need_fulfillment_growth,
    _need_growth_threshold_met,
    _next_luxury_request_rate,
    _solve_for_allocation,
    plan_tick,
)
from experiments.run_economy import generate_data


_INVESTMENTS = (0.51, 0.52, 0.55, 0.60)
_INITIAL_INVENTORY = {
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
_LUXURY_WANT_STEPS = {"Profile 1": 0.005, "Profile 2": 0.01}
_LUXURY_PRICE = 1.0
_FEASIBILITY_TOLERANCE = 1e-10
_BUDGET_TOLERANCE = 1e-8


def _market_allocation(
    production_df,
    population,
    inventory,
    io_coeff_functions,
    luxury_wants,
    request_rates,
):
    """Clear equal-income demand for the economy's single luxury good.

    The luxury-good price is the numeraire (1). Each citizen has an equal
    budget, and chooses min(budget / price, their submitted luxury want).
    """
    goods = list(population.goods)
    if "Luxury Good" not in goods:
        raise ValueError("the market experiment requires a 'Luxury Good'")

    luxury_indices = [
        index for index, good in enumerate(goods) if good == "Luxury Good"
    ]
    if len(luxury_indices) != 1:
        raise ValueError("the market experiment supports one luxury good")
    luxury_index = luxury_indices[0]
    for profile, wants in luxury_wants.items():
        if any(
            want > 0 and index != luxury_index
            for index, want in enumerate(wants)
        ):
            raise ValueError(
                "the market experiment supports wants for 'Luxury Good' only"
            )

    profile_names = list(population.demand_vectors)
    needs = np.asarray(
        [population.demand_vectors[name] for name in profile_names],
        dtype="double",
    )
    requested_caps = np.asarray(
        [
            luxury_wants[name] * request_rates[name]
            for name in profile_names
        ],
        dtype="double",
    )
    def allocation_at_budget(budget):
        allocation = needs.copy()
        allocation[:, luxury_index] += np.minimum(
            requested_caps[:, luxury_index],
            budget / _LUXURY_PRICE,
        )
        return allocation

    def solve_if_feasible(allocation):
        x, A, I, y = _solve_for_allocation(
            production_df,
            population,
            allocation,
            io_coeff_functions,
        )
        if np.any(x[:len(inventory)] > inventory + _FEASIBILITY_TOLERANCE):
            return None
        return x, A, I, y

    needs_result = solve_if_feasible(needs)
    if needs_result is None:
        zero_wants = {
            name: np.zeros(len(goods)) for name in profile_names
        }
        zero_rates = {name: 0.0 for name in profile_names}
        result = plan_tick(
            production_df,
            population,
            inventory,
            io_coeff_functions,
            zero_wants,
            zero_rates,
        )
        return result[0], result[1], result[2], result[3], result[4], result[5], 0.0

    upper_budget = float(requested_caps[:, luxury_index].max())
    upper_result = solve_if_feasible(allocation_at_budget(upper_budget))
    if upper_result is not None:
        budget = upper_budget
        production_result = upper_result
    else:
        lower_budget = 0.0
        production_result = needs_result
        for _ in range(32):
            candidate_budget = (lower_budget + upper_budget) / 2
            candidate_result = solve_if_feasible(
                allocation_at_budget(candidate_budget)
            )
            if candidate_result is None:
                upper_budget = candidate_budget
            else:
                lower_budget = candidate_budget
                production_result = candidate_result
            if upper_budget - lower_budget <= _BUDGET_TOLERANCE:
                break
        budget = lower_budget

    x, A, I, y = production_result
    allocation = allocation_at_budget(budget)
    utilities = {}
    for index, name in enumerate(profile_names):
        utilities[name] = population.utility(
            name,
            allocation[index],
            luxury_wants=requested_caps[index],
        )
    need_fulfillment = min(value[0] for value in utilities.values())
    received = pd.DataFrame(
        [
            {"Name": name, **dict(zip(goods, allocation[index]))}
            for index, name in enumerate(profile_names)
        ]
    )
    X = I - A
    y_hat = np.asarray(X.dot(x), dtype="double")
    return x, y, y_hat, need_fulfillment, received, utilities, budget


def _utility_prefers(left, right, tolerance=1e-10):
    if left[0] > right[0] + tolerance:
        return True
    if abs(left[0] - right[0]) <= tolerance:
        return left[1] > right[1] + tolerance
    return False


def _fairness_metrics(population, allocations):
    """Measure envy and equal-share proportionality across profile groups."""
    profile_names = list(population.demand_vectors)
    mean_allocation = sum(
        population.counts[name] * allocations[name] for name in profile_names
    ) / population.total_count
    envying_citizens = 0
    envy_pairs = 0
    proportional_citizens = 0

    for profile in profile_names:
        own_utility = population.utility(
            profile,
            allocations[profile],
            population.luxury_max_wants[profile],
        )
        envy_from_other = False
        for other in profile_names:
            if other == profile or not population.counts[other]:
                continue
            other_bundle_utility = population.utility(
                profile,
                allocations[other],
                population.luxury_max_wants[profile],
            )
            if _utility_prefers(other_bundle_utility, own_utility):
                envy_from_other = True
                envy_pairs += population.counts[profile] * population.counts[other]
        if envy_from_other:
            envying_citizens += population.counts[profile]

        equal_share_utility = population.utility(
            profile,
            mean_allocation,
            population.luxury_max_wants[profile],
        )
        if not _utility_prefers(equal_share_utility, own_utility):
            proportional_citizens += population.counts[profile]

    return {
        "envying_citizens": envying_citizens,
        "envy_pairs": envy_pairs,
        "equal_share_proportional_citizens": proportional_citizens,
    }


def generate_market_data(noise=False, n_ticks=1000, seed=0):
    production_df = pd.read_csv("data/village/production.csv")
    demand_df = pd.read_csv("data/village/profiles.csv")
    luxury_max_wants_df = pd.read_csv("data/village/luxury_profiles.csv")
    population = CitizenPopulation.from_dataframe(
        demand_df,
        counts={"Profile 1": 800, "Profile 2": 500},
        luxury_max_wants_df=luxury_max_wants_df,
    )

    nonzero_luxury_goods = {
        good
        for profile in population.luxury_max_wants.values()
        for good, want in zip(population.goods, profile)
        if want > 0
    }
    if nonzero_luxury_goods != {"Luxury Good"}:
        raise ValueError(
            "the equal-income market currently supports only Luxury Good; "
            "found {}".format(sorted(nonzero_luxury_goods))
        )

    a, b = get_io_approximations()
    io_coeff_functions = [(1, 1, a), (1, 1, b)]
    production_names = list(production_df["Type"])
    records = []
    np.random.seed(seed)

    for investment in _INVESTMENTS:
        population.reset_luxury_fulfillment_totals()
        need_fulfillment = 0.0
        luxury_wants = {
            name: np.zeros(len(population.goods))
            for name in population.demand_vectors
        }
        luxury_request_rates = {
            name: 0.0 for name in population.demand_vectors
        }
        latent_wants = {
            name: np.zeros(len(population.goods))
            for name in population.demand_vectors
        }
        previous_need_fulfillment = {
            name: None for name in population.demand_vectors
        }
        fulfillment_history = {
            name: [] for name in population.demand_vectors
        }
        inventory = np.zeros(len(production_df))
        for good, amount in _INITIAL_INVENTORY.items():
            if good in production_names:
                inventory[production_names.index(good)] = amount

        for tick in range(n_ticks):
            if need_fulfillment > 0.999:
                continue

            x, _, _, need_fulfillment, received, utilities, budget = (
                _market_allocation(
                    production_df,
                    population,
                    inventory,
                    io_coeff_functions,
                    luxury_wants,
                    luxury_request_rates,
                )
            )

            inventory[1] += x[1]
            inventory[0] -= x[0] * (1 - investment)
            inventory[0] += x[0] * investment
            if noise and np.random.random() < 0.1:
                inventory[1] *= 0.8
                inventory[0] *= 0.8

            record = {
                "tick": tick,
                "investment": investment,
                "need_fulfillment": need_fulfillment,
                "market_price__Luxury Good": _LUXURY_PRICE,
                "market_budget_per_citizen": budget,
            }
            market_allocations = {
                profile: received.loc[
                    received["Name"] == profile,
                    list(population.goods),
                ].iloc[0].to_numpy(dtype="double")
                for profile in population.demand_vectors
            }
            record.update(
                {
                    "market_{}".format(name): value
                    for name, value in _fairness_metrics(
                        population,
                        market_allocations,
                    ).items()
                }
            )
            total_requested = 0.0
            total_fulfilled = 0.0
            next_wants = {}

            for profile in population.demand_vectors:
                count = population.counts[profile]
                request_rate = luxury_request_rates[profile]
                requested = luxury_wants[profile] * request_rate
                needs = population.demand_vectors[profile]
                profile_received = received.loc[
                    received["Name"] == profile,
                    list(population.goods),
                ].iloc[0].to_numpy(dtype="double")
                fulfilled = np.minimum(
                    np.maximum(profile_received - needs, 0),
                    requested,
                )
                population.record_luxury_fulfillment(profile, fulfilled)
                needs_fulfilled = utilities[profile][0] >= 1 - 1e-8
                active = bool(np.any(luxury_wants[profile] > 0))
                request_fulfilled = _luxury_request_fulfilled(
                    requested,
                    fulfilled,
                    needs_fulfilled,
                    active,
                )
                previous = previous_need_fulfillment[profile]
                growth = _need_fulfillment_growth(
                    utilities[profile][0],
                    previous,
                )
                threshold_met = _need_growth_threshold_met(
                    utilities[profile][0],
                    previous,
                )
                record["need_fulfillment__{}".format(profile)] = (
                    utilities[profile][0]
                )
                record["need_fulfillment_growth__{}".format(profile)] = (
                    growth if growth is not None else np.nan
                )
                record["luxury_request_rate__{}".format(profile)] = request_rate
                record["luxury_request_fully_fulfilled__{}".format(profile)] = (
                    request_fulfilled
                )
                record["luxury_requested_per_citizen__{}__Luxury Good".format(
                    profile
                )] = requested[population.goods.index("Luxury Good")]
                record["luxury_fulfilled_per_citizen__{}__Luxury Good".format(
                    profile
                )] = fulfilled[population.goods.index("Luxury Good")]
                for good, amount in zip(population.goods, profile_received):
                    record[
                        "market_allocation_per_citizen__{}__{}".format(profile, good)
                    ] = amount

                luxury_index = population.goods.index("Luxury Good")
                total_requested += requested[luxury_index] * count
                total_fulfilled += fulfilled[luxury_index] * count
                request_rates_next = _next_luxury_request_rate(
                    request_rate,
                    active,
                    request_fulfilled,
                )
                luxury_request_rates[profile] = request_rates_next

                step = np.where(
                    population.luxury_max_wants[profile] > 0,
                    _LUXURY_WANT_STEPS[profile],
                    0,
                )
                fulfillment_history[profile].append(request_fulfilled)
                if len(fulfillment_history[profile]) > 2:
                    fulfillment_history[profile].pop(0)
                fulfilled_last_two = (
                    len(fulfillment_history[profile]) == 2
                    and all(fulfillment_history[profile])
                )
                (
                    latent_wants[profile],
                    next_wants[profile],
                    _,
                ) = _advance_luxury_wants(
                    latent_wants[profile],
                    population.luxury_max_wants[profile],
                    step,
                    threshold_met,
                    fulfilled_last_two,
                )
                previous_need_fulfillment[profile] = utilities[profile][0]

            record["luxury_requested_total__Luxury Good"] = total_requested
            record["luxury_fulfilled_total__Luxury Good"] = total_fulfilled
            record["luxury_fulfillment_rate__total__Luxury Good"] = (
                total_fulfilled / total_requested if total_requested > 0 else 1.0
            )
            luxury_wants = next_wants
            records.append(record)

    return pd.DataFrame(records)


def generate_comparison(
    noise=False,
    csv="./output/results/market-comparison.csv",
    n_ticks=1000,
    seed=0,
):
    """Run both planners with the same seed and write paired metrics."""
    os.makedirs(os.path.dirname(os.path.abspath(csv)), exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        baseline_path = os.path.join(directory, "baseline.csv")
        np.random.seed(seed)
        with redirect_stdout(io.StringIO()):
            generate_data(noise, baseline_path, n_ticks=n_ticks)
        baseline = pd.read_csv(baseline_path)

    market = generate_market_data(noise=noise, n_ticks=n_ticks, seed=seed)
    baseline = baseline.loc[:, [
        column for column in baseline.columns
        if not column.startswith("Unnamed:")
    ]]
    demand_df = pd.read_csv("data/village/profiles.csv")
    luxury_max_wants_df = pd.read_csv("data/village/luxury_profiles.csv")
    population = CitizenPopulation.from_dataframe(
        demand_df,
        counts={"Profile 1": 800, "Profile 2": 500},
        luxury_max_wants_df=luxury_max_wants_df,
    )
    fairness_records = []
    for _, row in baseline.iterrows():
        allocations = {}
        for profile in population.demand_vectors:
            need_fulfillment = row[
                "baseline_need_fulfillment__{}".format(profile)
            ]
            allocations[profile] = np.asarray(
                [
                    row["baseline_need_per_citizen__{}__{}".format(profile, good)]
                    * need_fulfillment
                    + row[
                        "luxury_fulfilled_per_citizen__{}__{}".format(profile, good)
                    ]
                    for good in population.goods
                ],
                dtype="double",
            )
        fairness_records.append(
            _fairness_metrics(population, allocations)
        )
    baseline = pd.concat(
        [
            baseline.reset_index(drop=True),
            pd.DataFrame(fairness_records).add_prefix("baseline_"),
        ],
        axis=1,
    )

    baseline_columns = [
        "tick",
        "investment",
        r"$\mathcal{EG}_p$",
        "baseline_need_fulfillment__Profile 1",
        "baseline_need_fulfillment__Profile 2",
        "luxury_fulfilled_total__Luxury Good",
        "luxury_fulfillment_rate__total__Luxury Good",
        "baseline_envying_citizens",
        "baseline_envy_pairs",
        "baseline_equal_share_proportional_citizens",
    ]
    market_columns = [
        "tick",
        "investment",
        "need_fulfillment",
        "need_fulfillment__Profile 1",
        "need_fulfillment__Profile 2",
        "luxury_fulfilled_total__Luxury Good",
        "luxury_fulfillment_rate__total__Luxury Good",
        "market_price__Luxury Good",
        "market_budget_per_citizen",
        "market_envying_citizens",
        "market_envy_pairs",
        "market_equal_share_proportional_citizens",
    ]
    comparison = baseline[baseline_columns].merge(
        market[market_columns],
        on=["investment", "tick"],
        how="outer",
        suffixes=("_baseline", "_market"),
    )
    comparison.to_csv(csv, index=False)
    return comparison


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Compare the existing planner with equal-income luxury allocation."
    )
    parser.add_argument("--noisy", action="store_true")
    parser.add_argument("--ticks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default="./output/results/market-comparison.csv",
    )
    args = parser.parse_args()
    generate_comparison(
        noise=args.noisy,
        csv=args.output,
        n_ticks=args.ticks,
        seed=args.seed,
    )
