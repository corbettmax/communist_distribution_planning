import numpy as np
np.set_printoptions(formatter={'float': '{: 0.3f}'.format})
import pandas as pd
from utils import full_matrix
from scipy.sparse import csc_matrix, linalg
from scipy.sparse.linalg import lsmr
from coeffs import get_io_approximations
from argparse import ArgumentParser
from citizen_population import CitizenPopulation

_INITIAL_LUXURY_REQUEST_RATE = 0.0
_LUXURY_REQUEST_RATE_STEP = 0.000001 / 100
_RESOURCE_FEASIBILITY_TOLERANCE = 1e-10


def _next_luxury_request_rate(current_rate, active, fulfilled):
    if not active:
        return current_rate
    if not fulfilled:
        return _INITIAL_LUXURY_REQUEST_RATE
    return min(current_rate + _LUXURY_REQUEST_RATE_STEP, 1.0)


def _luxury_request_fulfilled(requested, fulfilled, needs_fulfilled, active):
    if not active:
        return False
    if not np.any(requested > 0):
        return True
    return bool(
        needs_fulfilled
        and np.all(fulfilled >= requested * (1 - 1e-8))
    )


def get_coeff_matrix(A, I, xtm, io_coeff_functions):
    if io_coeff_functions is not None:
        for (i, j, f) in io_coeff_functions:
            A[i, j] = f(xtm[j])
    return I - A


def solve_eq(X, y, io_coeff_functions, A, I, xtm):
    if (io_coeff_functions is None):
        x = lsmr(X.astype("double"), y.astype("double"), maxiter=100000, atol=0, btol=0, conlim=0)[0]
    else:
        x = xtm + 0.001
        for i in range(3):
            X = get_coeff_matrix(A, I, x, io_coeff_functions)
            x = linalg.spsolve(
                csc_matrix(X, dtype="double"),
                y.astype("double"),
            )
    return x


def _solve_for_allocation(production_df, population, allocation, io_coeff_functions):
    demand_df = population.to_dataframe()
    for profile_index in range(len(population.demand_vectors)):
        demand_df.loc[profile_index, list(population.goods)] = allocation[profile_index]

    v, _ = full_matrix(production_df.copy(), demand_df, 1)
    A = v[:, :-1].copy()
    I = np.eye(A.shape[0])
    y = v[:, -1].astype("double")
    n_profiles = len(population.demand_vectors)
    y[-n_profiles:] = population.count_vector()
    x = solve_eq(I - A, y, io_coeff_functions, A, I, y)
    if not np.all(np.isfinite(x)):
        raise RuntimeError("input-output solver returned a non-finite production plan")
    return x, A, I, y


def plan_tick(
    production_df,
    population,
    ub,
    io_coeff_functions,
    luxury_wants=None,
    luxury_request_rates=None,
):
    """Plan a tick and return production, needs fulfillment, allocations, and utilities."""
    desired_wants = population.validate_luxury_wants(luxury_wants)
    profile_names = list(population.demand_vectors)
    if luxury_request_rates is None:
        luxury_request_rates = {
            name: _INITIAL_LUXURY_REQUEST_RATE for name in profile_names
        }
    if set(luxury_request_rates) != set(profile_names):
        raise ValueError("luxury request rates must match the population profiles")
    request_rates = {}
    for name, rate in luxury_request_rates.items():
        rate = float(rate)
        if not np.isfinite(rate) or rate < 0 or rate > 1:
            raise ValueError("luxury request rates must be between zero and one")
        request_rates[name] = rate
    needs = np.asarray(
        [population.demand_vectors[name] for name in profile_names],
        dtype="double",
    )
    wants_matrix = np.asarray(
        [desired_wants[name] for name in profile_names],
        dtype="double",
    ) * np.asarray([request_rates[name] for name in profile_names])[:, None]
    n_profiles, n_goods = needs.shape
    counts = population.count_vector().astype(int)
    total_workers = population.total_count

    if ub is None:
        accepted_counts = counts.copy()
        allocation = needs + wants_matrix
    else:
        available = np.asarray(ub, dtype="double")
        n_production = len(production_df)
        if (
            available.ndim != 1
            or len(available) > n_production
            or not np.all(np.isfinite(available))
            or np.any(available < 0)
        ):
            raise ValueError("labor and inventory bounds must be finite and non-negative")

        def available_for_workers(worker_count):
            worker_share = worker_count / total_workers
            worker_available = available.copy()
            for index, kind in enumerate(
                production_df["Type"].tolist()[:len(available)]
            ):
                if isinstance(kind, str) and kind.startswith("Lb("):
                    worker_available[index] *= worker_share
            return worker_available

        def solve_cached(flat_allocation, worker_count):
            allocation = np.asarray(flat_allocation, dtype="double").reshape(
                n_profiles, n_goods
            )
            key = (tuple(allocation.ravel()), worker_count)
            if cache["key"] != key:
                result = _solve_for_allocation(
                    production_df,
                    population,
                    allocation,
                    io_coeff_functions,
                )
                cache["key"] = key
                cache["result"] = result
            return cache["result"]

        def resource_slack(flat_allocation, worker_count):
            x = solve_cached(flat_allocation, worker_count)[0]
            worker_available = available_for_workers(worker_count)
            return np.concatenate(
                [x[:n_production], worker_available - x[:len(available)]]
            )

        def allocation_for_workers(worker_counts):
            accepted_wants = np.zeros_like(wants_matrix)
            for index, count in enumerate(counts):
                if count:
                    accepted_wants[index] = (
                        wants_matrix[index] * worker_counts[index] / count
                    )
            return needs + accepted_wants

        zero_request = np.all(wants_matrix == 0, axis=1)
        accepted_counts = np.where(zero_request, counts, 0)
        cache = {"key": None, "result": None}
        needs_feasible_with_all_workers = np.all(
            resource_slack(needs.ravel(), total_workers)
            >= -_RESOURCE_FEASIBILITY_TOLERANCE
        )

        if needs_feasible_with_all_workers:
            ordered_profiles = sorted(
                (
                    index
                    for index in range(n_profiles)
                    if counts[index] > 0 and not zero_request[index]
                ),
                key=lambda index: (float(wants_matrix[index].sum()), index),
            )
            for index in ordered_profiles:
                max_count = int(counts[index])
                lower, upper = 0, max_count

                def candidate_feasible(candidate_count):
                    candidate_counts = accepted_counts.copy()
                    candidate_counts[index] = candidate_count
                    requested = allocation_for_workers(candidate_counts)
                    if np.all(
                        resource_slack(
                            requested.ravel(),
                            int(candidate_counts.sum()),
                        )
                        >= -_RESOURCE_FEASIBILITY_TOLERANCE
                    ):
                        return True
                    return False

                if candidate_feasible(upper):
                    lower = upper
                elif candidate_feasible(0):
                    while lower < upper:
                        candidate = (lower + upper + 1) // 2
                        if candidate_feasible(candidate):
                            lower = candidate
                        else:
                            upper = candidate - 1
                else:
                    probe = 1
                    while probe < upper and not candidate_feasible(probe):
                        probe = min(probe * 2, upper)
                    if candidate_feasible(probe):
                        lower = probe
                        while lower < upper:
                            candidate = (lower + upper + 1) // 2
                            if candidate_feasible(candidate):
                                lower = candidate
                            else:
                                upper = candidate - 1
                    else:
                        for candidate in range(1, upper):
                            if candidate_feasible(candidate):
                                lower = candidate

                accepted_counts[index] = lower
                if lower < max_count:
                    break

        working_count = int(accepted_counts.sum())
        needs_feasible = np.all(
            resource_slack(needs.ravel(), working_count)
            >= -_RESOURCE_FEASIBILITY_TOLERANCE
        )
        if needs_feasible:
            need_satisfaction = 1.0
            allocation = allocation_for_workers(accepted_counts)
        else:
            accepted_counts = np.where(zero_request, counts, 0)
            working_count = int(accepted_counts.sum())
            lower, upper = 0.0, 1.0
            for _ in range(24):
                candidate = (lower + upper) / 2
                if np.all(
                    resource_slack(
                        (candidate * needs).ravel(),
                        working_count,
                    )
                    >= -_RESOURCE_FEASIBILITY_TOLERANCE
                ):
                    lower = candidate
                else:
                    upper = candidate
            need_satisfaction = lower
            allocation = need_satisfaction * needs

    x, A, I, y = _solve_for_allocation(
        production_df,
        population,
        allocation,
        io_coeff_functions,
    )
    if ub is not None:
        worker_available = available_for_workers(int(accepted_counts.sum()))
        if np.any(
            x[:len(worker_available)]
            > worker_available + _RESOURCE_FEASIBILITY_TOLERANCE
        ):
            raise RuntimeError("planner returned a plan exceeding available resources")

    utilities = {}
    for index, name in enumerate(profile_names):
        need_utility, _ = population.utility(
            name,
            allocation[index],
            np.zeros(n_goods),
        )
        accepted_share = accepted_counts[index] / counts[index] if counts[index] else 0
        luxury_utility = accepted_share * float(np.log1p(wants_matrix[index]).sum())
        utilities[name] = (need_utility, luxury_utility)
    need_fulfillment = min(value[0] for value in utilities.values())
    X = get_coeff_matrix(A.copy(), I, x, io_coeff_functions)
    y_hat = np.array(X.dot(x), dtype="double")
    received = pd.DataFrame(
        [
            {"Name": name, **dict(zip(population.goods, allocation[index]))}
            for index, name in enumerate(profile_names)
        ]
    )
    adjusted_wants = pd.DataFrame(
        [
            {
                "Name": name,
                **dict(zip(
                    population.goods,
                    wants_matrix[index]
                    if accepted_counts[index]
                    else np.zeros(n_goods),
                )),
                "Workers accepted": int(accepted_counts[index]),
                "Workers refused": int(counts[index] - accepted_counts[index]),
            }
            for index, name in enumerate(profile_names)
        ]
    )
    return x, y, y_hat, need_fulfillment, received, utilities, adjusted_wants


def solve(
    production_df,
    population,
    ub,
    io_coeff_functions,
    luxury_wants=None,
    luxury_request_rates=None,
):
    result = plan_tick(
        production_df,
        population,
        ub,
        io_coeff_functions,
        luxury_wants,
        luxury_request_rates,
    )
    return result[:4]


def _need_fulfillment_growth(current, previous):
    if previous is None or previous <= 1e-12:
        return None
    return (current - previous) / previous


def _need_growth_threshold_met(current, previous):
    if previous is None:
        return False
    if previous <= 1e-12:
        return current > previous + 1e-12
    return (current - previous) / previous >= 0.01


def _advance_luxury_wants(current, maximum, step, threshold_met, fulfilled_last_two):
    if threshold_met:
        if not np.any(current > 0):
            updated = np.minimum(current + step, maximum)
        elif fulfilled_last_two:
            updated = np.minimum(current + step, maximum)
        else:
            updated = current.copy()
        next_request = updated.copy()
    else:
        updated = np.maximum(current - step, 0)
        next_request = np.zeros_like(updated)

    if np.any(updated > current + 1e-12):
        direction = "increase"
    elif np.any(updated < current - 1e-12):
        direction = "decrease"
    else:
        direction = "unchanged"
    return updated, next_request, direction


def generate_data(noise, csv, n_ticks=1000):
    production_df = pd.read_csv("data/selviaria.csv")
    demand_df = pd.read_csv("data/selveria_profiles.csv")
    luxury_max_wants_df = pd.read_csv("data/selviaria_luxury_profiles.csv")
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
        hu = 0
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
            "Lucloelium": 2,
            "Vorpal Pick +1": 5,
            "T-ring": 100000,
            "Luxury Good": 100000,
            "Luxury Industry Good": 100000,
            "Lb(Lucloelium)": 100000,
            "Lb(Vorpal Pick +1)": 700000,
            "Lb(T-ring)": 700000,
            "Lb(Luxury Good)": 700000,
            "Lb(Luxury Industry Good)": 700000,
        }
        for name, amount in initial_inventory.items():
            if name in production_names:
                total_inventory[production_names.index(name)] = amount

        for i in range(n_ticks):
            if (hu > 0.999):
                continue
            x, y, y_hat, hu, received, utilities, _ = plan_tick(
                production_df,
                population,
                total_inventory,
                io_coeff_functions,
                luxury_wants,
                luxury_request_rates,
            )

            total_inventory[1] += x[1]
            total_inventory[0] -= x[0] * (1 - investment)
            total_inventory[0] += x[0] * investment

            if (noise):
                if (np.random.random() < 0.1):
                    total_inventory[1] = total_inventory[1] * 0.8
                    total_inventory[0] = total_inventory[0] * 0.8

            record = {
                "tick": i,
                r"$\mathcal{EG}_p$": hu,
                "investment": investment,
            }
            total_requested = np.zeros(len(population.goods))
            total_fulfilled = np.zeros(len(population.goods))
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

            luxury_wants = next_wants
            records.append(record)
            print(i, investment, hu)

    df = pd.DataFrame(records)
    df.to_csv(csv)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('-noisy', action='store_true')

    args = parser.parse_args()
    if(args.noisy):
        generate_data(True, csv="./plot_data/selviaria-noise.csv")
    else:
        generate_data(False, csv="./plot_data/selviaria.csv")
