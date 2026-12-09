import numpy as np
np.set_printoptions(formatter={"float": "{: 0.3f}".format})
import pandas as pd
from argparse import ArgumentParser

from planning.population import CitizenPopulation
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


def generate_data(noise, csv, n_ticks=1000):
    production_df = pd.read_csv("data/village/production.csv")
    demand_df = pd.read_csv("data/village/profiles.csv")
    luxury_max_wants_df = pd.read_csv("data/village/luxury_profiles.csv")
    population = CitizenPopulation.from_dataframe(
        demand_df,
        counts={"Profile 1": 800, "Profile 2": 500},
        luxury_max_wants_df=luxury_max_wants_df,
    )

    n_production_items = len(production_df)

    a, b = get_io_approximations()
    io_coeff_functions = [(1, 1, a), (1, 1, b)]

    luxury_want_steps = {"Profile 1": 0.005, "Profile 2": 0.01}
    if set(luxury_want_steps) != set(population.demand_vectors):
        raise ValueError("luxury-want steps must match the population profiles")

    records = []

    for investment in (0.51, 0.52, 0.55, 0.60):
        population.reset_luxury_fulfillment_totals()
        humanity = 0
        luxury_wants = {
            name: np.zeros(len(population.goods))
            for name in population.demand_vectors
        }
        luxury_request_rates = {
            name: _INITIAL_LUXURY_REQUEST_RATE
            for name in population.demand_vectors
        }
        latent_luxury_wants = {
            name: np.zeros(len(population.goods))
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
            if (humanity > 0.999):
                continue
            x, y, y_hat, humanity, received, utilities, _ = plan_tick(
                production_df,
                population,
                total_inventory,
                io_coeff_functions,
                luxury_wants,
                luxury_request_rates,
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
                if (np.random.random() < 0.1):
                    total_inventory[1] = total_inventory[1] * 0.8
                    total_inventory[0] = total_inventory[0] * 0.8

            record = {
                "tick": i,
                r"$\mathcal{EG}_p$": humanity,
                "investment": investment,
            }
            total_requested = np.zeros(len(population.goods))
            total_fulfilled = np.zeros(len(population.goods))
            profile_luxury_fulfillment_rates = {}
            next_wants = {}
            increased_this_tick = False
            decreased_this_tick = False

            for profile in population.demand_vectors:
                count = population.counts[profile]
                request_rate = luxury_request_rates[profile]
                requested = luxury_wants[profile] * request_rate
                needs = population.demand_vectors[profile]
                profile_received = received.loc[
                    received["Name"] == profile, list(population.goods)
                ].iloc[0].to_numpy(dtype="double")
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
                baseline_needs_fulfilled = utilities[profile][0] >= 1 - 1e-8
                luxury_request_active = bool(np.any(luxury_wants[profile] > 0))
                luxury_request_fulfilled = _luxury_request_fulfilled(
                    requested,
                    fulfilled,
                    baseline_needs_fulfilled,
                    luxury_request_active,
                )
                previous_fulfillment = previous_need_fulfillment[profile]
                fulfillment_growth = _need_fulfillment_growth(
                    utilities[profile][0],
                    previous_fulfillment,
                )
                threshold_met = _need_growth_threshold_met(
                    utilities[profile][0],
                    previous_fulfillment,
                )
                record["baseline_need_fulfillment__{}".format(profile)] = (
                    utilities[profile][0]
                )
                record["need_fulfillment_growth__{}".format(profile)] = (
                    fulfillment_growth if fulfillment_growth is not None else np.nan
                )
                record["luxury_threshold_met__{}".format(profile)] = threshold_met
                record["luxury_request_active__{}".format(profile)] = (
                    luxury_request_active
                )
                record["luxury_request_rate__{}".format(profile)] = request_rate
                next_request_rate = _next_luxury_request_rate(
                    request_rate,
                    luxury_request_active,
                    luxury_request_fulfilled,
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
                previous_need_fulfillment[profile] = utilities[profile][0]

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

            luxury_wants = next_wants
            records.append(record)
            print(i, investment, humanity)

    df = pd.DataFrame(records)
    df.to_csv(csv)


def main():
    parser = ArgumentParser()
    parser.add_argument('-noisy', action='store_true')

    args = parser.parse_args()
    if(args.noisy):
        generate_data(True, csv="./output/results/selviaria-noise.csv")
    else:
        generate_data(False, csv="./output/results/selviaria.csv")


if __name__ == "__main__":
    main()
