import math
import os

try:
    import resource
except ImportError:
    resource = None

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, linalg
from scipy.sparse.linalg import lsmr

from .population import CitizenPopulation


_INITIAL_LUXURY_REQUEST_RATE = 0.0
_LUXURY_REQUEST_RATE_STEP = 0.000001 / 100
_RESOURCE_FEASIBILITY_TOLERANCE = 1e-10
_ALLOCATION_POLICIES = (
    "joint",
    "needs_first_standardized_luxury",
    "needs_first_standardized_all_goods",
)


def full_matrix(production_df, demand_df, overcompletion):
    indices = list(demand_df["Name"])

    profile_columns = pd.DataFrame(
        0.0,
        index=production_df.index,
        columns=indices,
    )
    production_df = pd.concat(
        [
            production_df.iloc[:, :-1],
            profile_columns,
            production_df.iloc[:, -1:],
        ],
        axis=1,
    )

    for idx in indices:
        row = [0] * len(production_df.columns)
        row[0] = idx
        row[-1] = overcompletion
        production_df = pd.concat(
            [production_df, pd.DataFrame([dict(zip(production_df.columns, row))])],
            ignore_index=True,
        )

    basic_industries = list(demand_df.columns)[1:]
    for industry in basic_industries:
        for name in indices:
            values = demand_df.loc[demand_df["Name"] == name, industry]
            value = float(values.iloc[0]) if len(values) else 0.0
            production_df.loc[production_df["Type"] == industry, name] = value

    matrix = production_df.values[:, 1:]
    return matrix, production_df


def memory_limit():
    if resource is None:
        return
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (get_memory() * 1024 / 2, hard))


def get_memory():
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("avail_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.avail_phys // 1024
        return 0

    with open("/proc/meminfo", "r") as mem:
        free_memory = 0
        for line in mem:
            fields = line.split()
            if fields[0] in ("MemFree:", "Buffers:", "Cached:"):
                free_memory += int(fields[1])
    return free_memory


def convert_size(size, suffix):
    if size == 0:
        return "0" + suffix
    size_name = ("", "K", "M", "G", "T", "P", "E", "Z", "Y")
    size_name = [name + suffix for name in size_name]
    index = int(math.floor(math.log(size, 1000)))
    scaled = round(size / math.pow(1000, index), 2)
    return "%s%s" % (scaled, size_name[index])


def convert_size_round(size, suffix):
    if size == 0:
        return "0" + suffix
    size_name = ("", "K", "M", "G", "T", "P", "E", "Z", "Y")
    size_name = [name + suffix for name in size_name]
    index = int(math.floor(math.log(size, 1000)))
    scaled = int(round(size / math.pow(1000, index), 2))
    return "%s%s" % (scaled, size_name[index])


def convert_size_bytes(size_bytes):
    if size_bytes == 0:
        return "0B"
    size_name = ("B", "KB", "MB", "GB", "TB", "PB", "EB", "ZB", "YB")
    index = int(math.floor(math.log(size_bytes, 1024)))
    scaled = round(size_bytes / math.pow(1024, index), 2)
    return "%s %s" % (scaled, size_name[index])


def get_density(mat):
    return mat.getnnz() / np.prod(mat.shape)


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
    return bool(needs_fulfilled and np.all(fulfilled >= requested * (1 - 1e-8)))


def get_coeff_matrix(A, I, xtm, io_coeff_functions):
    if io_coeff_functions is not None:
        for i, j, function in io_coeff_functions:
            A[i, j] = function(xtm[j])
    return I - A


def solve_eq(X, y, io_coeff_functions, A, I, xtm):
    if io_coeff_functions is None:
        x = lsmr(
            X.astype("double"),
            y.astype("double"),
            maxiter=100000,
            atol=0,
            btol=0,
            conlim=0,
        )[0]
    else:
        x = xtm + 0.001
        for _ in range(3):
            X = get_coeff_matrix(A, I, x, io_coeff_functions)
            x = linalg.spsolve(csc_matrix(X, dtype="double"), y.astype("double"))
    return x


def _solve_for_allocation(production_df, population, allocation, io_coeff_functions):
    demand_df = population.to_dataframe()
    for profile_index in range(len(population.demand_vectors)):
        demand_df.loc[profile_index, list(population.goods)] = allocation[profile_index]

    matrix, _ = full_matrix(production_df.copy(), demand_df, 1)
    A = matrix[:, :-1].copy()
    I = np.eye(A.shape[0])
    y = matrix[:, -1].astype("double")
    n_profiles = len(population.demand_vectors)
    y[-n_profiles:] = population.count_vector()
    x = solve_eq(I - A, y, io_coeff_functions, A, I, y)
    if not np.all(np.isfinite(x)):
        raise RuntimeError("input-output solver returned a non-finite production plan")
    return x, A, I, y


def _available_for_workers(worker_count, available, total_workers, production_df):
    worker_share = worker_count / total_workers
    worker_available = available.copy()
    for index, kind in enumerate(production_df["Type"].tolist()[:len(available)]):
        if isinstance(kind, str) and kind.startswith("Lb("):
            worker_available[index] *= worker_share
    return worker_available


def _solve_cached(flat_allocation, worker_count, context):
    allocation = np.asarray(flat_allocation, dtype="double").reshape(
        context["n_profiles"], context["n_goods"]
    )
    key = (tuple(allocation.ravel()), worker_count)
    if context["cache"]["key"] != key:
        result = _solve_for_allocation(
            context["production_df"],
            context["population"],
            allocation,
            context["io_coeff_functions"],
        )
        context["cache"]["key"] = key
        context["cache"]["result"] = result
    return context["cache"]["result"]


def _resource_slack(flat_allocation, worker_count, context):
    x = _solve_cached(flat_allocation, worker_count, context)[0]
    worker_available = _available_for_workers(
        worker_count,
        context["available"],
        context["total_workers"],
        context["production_df"],
    )
    return np.concatenate(
        [x[:context["n_production"]], worker_available - x[:len(context["available"])]]
    )


def _maximum_feasible_scale(base_allocation, additional_demand, context):
    base_allocation = np.asarray(base_allocation, dtype="double")
    additional_demand = np.asarray(additional_demand, dtype="double")
    if not np.any(additional_demand):
        return 1.0

    def is_feasible(scale):
        allocation = base_allocation + scale * additional_demand
        return np.all(
            _resource_slack(
                allocation.ravel(),
                context["total_workers"],
                context,
            )
            >= -_RESOURCE_FEASIBILITY_TOLERANCE
        )

    if is_feasible(1.0):
        return 1.0

    lower, upper = 0.0, 1.0
    for _ in range(24):
        candidate = (lower + upper) / 2
        if is_feasible(candidate):
            lower = candidate
        else:
            upper = candidate
    return lower


def plan_tick(
    production_df,
    population,
    ub,
    io_coeff_functions,
    luxury_wants=None,
    luxury_request_rates=None,
    allocation_policy="joint",
):
    """Plan a tick and return production, needs fulfillment, allocations, and utilities."""
    if allocation_policy not in _ALLOCATION_POLICIES:
        raise ValueError(
            "allocation_policy must be one of {}".format(
                ", ".join(_ALLOCATION_POLICIES)
            )
        )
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
    requested_wants = np.asarray(
        [desired_wants[name] for name in profile_names],
        dtype="double",
    ) * np.asarray([request_rates[name] for name in profile_names])[:, None]
    counts = population.count_vector().astype(int)
    total_workers = population.total_count
    if allocation_policy in (
        "needs_first_standardized_luxury",
        "needs_first_standardized_all_goods",
    ):
        weighted_caps = np.asarray(
            [
                population.luxury_max_wants[name] * population.counts[name]
                for name in profile_names
            ],
            dtype="double",
        )
        standardized_bundle = weighted_caps.sum(axis=0) / total_workers
        standardized_rate = float(
            np.average(
                [request_rates[name] for name in profile_names],
                weights=counts,
            )
        )
        standardized_requests = np.broadcast_to(
            standardized_bundle * standardized_rate,
            needs.shape,
        )
        profile_caps = np.asarray(
            [population.luxury_max_wants[name] for name in profile_names],
            dtype="double",
        )
        wants_matrix = np.minimum(standardized_requests, profile_caps)
        if allocation_policy == "needs_first_standardized_all_goods":
            weighted_needs = np.asarray(
                [
                    population.demand_vectors[name] * population.counts[name]
                    for name in profile_names
                ],
                dtype="double",
            )
            standardized_needs = weighted_needs.sum(axis=0) / total_workers
            needs = np.broadcast_to(standardized_needs, needs.shape)
    else:
        wants_matrix = requested_wants
    demand = needs + wants_matrix
    n_profiles, n_goods = demand.shape

    if ub is None:
        allocation = demand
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

        context = {
            "available": available,
            "cache": {"key": None, "result": None},
            "io_coeff_functions": io_coeff_functions,
            "n_goods": n_goods,
            "n_profiles": n_profiles,
            "n_production": n_production,
            "population": population,
            "production_df": production_df,
            "total_workers": total_workers,
        }
        if allocation_policy in (
            "needs_first_standardized_luxury",
            "needs_first_standardized_all_goods",
        ):
            needs_scale = _maximum_feasible_scale(
                np.zeros_like(needs),
                needs,
                context,
            )
            needs_allocation = needs_scale * needs
            luxury_scale = _maximum_feasible_scale(
                needs_allocation,
                wants_matrix,
                context,
            )
            allocation = needs_allocation + luxury_scale * wants_matrix
        else:
            demand_feasible = np.all(
                _resource_slack(demand.ravel(), total_workers, context)
                >= -_RESOURCE_FEASIBILITY_TOLERANCE
            )
            if demand_feasible:
                allocation = demand
            else:
                lower, upper = 0.0, 1.0
                for _ in range(24):
                    candidate = (lower + upper) / 2
                    if np.all(
                        _resource_slack(
                            (candidate * demand).ravel(),
                            total_workers,
                            context,
                        )
                        >= -_RESOURCE_FEASIBILITY_TOLERANCE
                    ):
                        lower = candidate
                    else:
                        upper = candidate
                allocation = lower * demand

    x, A, I, y = _solve_for_allocation(
        production_df,
        population,
        allocation,
        io_coeff_functions,
    )
    if ub is not None:
        worker_available = _available_for_workers(
            total_workers,
            available,
            total_workers,
            production_df,
        )
        if np.any(
            x[:len(worker_available)]
            > worker_available + _RESOURCE_FEASIBILITY_TOLERANCE
        ):
            raise RuntimeError("planner returned a plan exceeding available resources")

    utilities = {}
    for index, name in enumerate(profile_names):
        utilities[name] = population.utility(
            name,
            allocation[index],
            wants_matrix[index],
        )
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
                **dict(
                    zip(
                        population.goods,
                        wants_matrix[index],
                    )
                ),
                "Workers accepted": int(counts[index]),
                "Workers refused": 0,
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
    allocation_policy="joint",
):
    result = plan_tick(
        production_df,
        population,
        ub,
        io_coeff_functions,
        luxury_wants,
        luxury_request_rates,
        allocation_policy,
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
        if not np.any(current > 0) or fulfilled_last_two:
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