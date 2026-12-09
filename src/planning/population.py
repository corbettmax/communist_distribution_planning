from numbers import Integral
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd


def truthful_demand_strategy(_profile, minimum_needs):
    return np.asarray(minimum_needs, dtype=float).copy()


class CitizenPopulation:
    def __init__(
        self,
        goods: Sequence[str],
        demand_vectors: Mapping[str, Sequence[float]],
        counts: Mapping[str, int],
        luxury_max_wants: Optional[Mapping[str, Sequence[float]]] = None,
        minimum_needs: Optional[Mapping[str, Sequence[float]]] = None,
        utility_values: Optional[Mapping[str, Sequence[float]]] = None,
        unmet_needs_utility: float = -1e9,
    ):
        self.goods = tuple(goods)
        if not self.goods or len(set(self.goods)) != len(self.goods):
            raise ValueError("goods must contain unique names")
        if not demand_vectors or set(demand_vectors) != set(counts):
            raise ValueError("each demand vector must have exactly one citizen count")

        self.demand_vectors = {}
        self.counts = {}
        for name, vector in demand_vectors.items():
            values = np.asarray(vector, dtype=float)
            if values.ndim != 1 or len(values) != len(self.goods):
                raise ValueError(
                    "demand vector {!r} must contain one value per good".format(name)
                )
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("demand values must be finite and non-negative")

            count = counts[name]
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                raise ValueError("citizen counts must be non-negative integers")
            self.demand_vectors[name] = values.copy()
            self.counts[name] = int(count)

        if minimum_needs is None:
            minimum_needs = demand_vectors
        if set(minimum_needs) != set(self.demand_vectors):
            raise ValueError("each profile must have exactly one minimum-needs vector")

        self.minimum_needs = {}
        for name, vector in minimum_needs.items():
            values = np.asarray(vector, dtype=float)
            if values.ndim != 1 or len(values) != len(self.goods):
                raise ValueError(
                    "minimum-needs vector {!r} must contain one value per good".format(
                        name
                    )
                )
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("minimum needs must be finite and non-negative")
            self.minimum_needs[name] = values.copy()

        if utility_values is None:
            utility_values = {
                name: np.ones(len(self.goods))
                for name in self.demand_vectors
            }
        if set(utility_values) != set(self.demand_vectors):
            raise ValueError("each profile must have exactly one utility-value vector")

        self.utility_values = {}
        for name, vector in utility_values.items():
            values = np.asarray(vector, dtype=float)
            if values.ndim != 1 or len(values) != len(self.goods):
                raise ValueError(
                    "utility-value vector {!r} must contain one value per good".format(
                        name
                    )
                )
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("utility values must be finite and non-negative")
            self.utility_values[name] = values.copy()

        self.unmet_needs_utility = float(unmet_needs_utility)
        if (
            not np.isfinite(self.unmet_needs_utility)
            or self.unmet_needs_utility >= 0
        ):
            raise ValueError("unmet-needs utility must be finite and negative")

        if luxury_max_wants is None:
            luxury_max_wants = {
                name: np.zeros(len(self.goods))
                for name in self.demand_vectors
            }
        if set(luxury_max_wants) != set(self.demand_vectors):
            raise ValueError("each profile must have exactly one luxury-want limit")

        self.luxury_max_wants = {}
        for name, vector in luxury_max_wants.items():
            values = np.asarray(vector, dtype=float)
            if values.ndim != 1 or len(values) != len(self.goods):
                raise ValueError(
                    "luxury-want limit {!r} must contain one value per good".format(name)
                )
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("luxury-want limits must be finite and non-negative")
            self.luxury_max_wants[name] = values.copy()

        self.total_luxuries_fulfilled = {
            name: np.zeros(len(self.goods))
            for name in self.demand_vectors
        }

        if not any(self.counts.values()):
            raise ValueError("the population must contain at least one citizen")

    def reset_luxury_fulfillment_totals(self):
        for total in self.total_luxuries_fulfilled.values():
            total.fill(0)

    def record_luxury_fulfillment(self, profile: str, fulfilled_per_citizen):
        if profile not in self.demand_vectors:
            raise KeyError("unknown citizen profile {!r}".format(profile))

        fulfilled = np.asarray(fulfilled_per_citizen, dtype=float)
        if (
            fulfilled.ndim != 1
            or len(fulfilled) != len(self.goods)
            or not np.all(np.isfinite(fulfilled))
            or np.any(fulfilled < 0)
        ):
            raise ValueError("fulfilled luxuries must be finite and non-negative")

        self.total_luxuries_fulfilled[profile] += (
            fulfilled * self.counts[profile]
        )

    @classmethod
    def from_dataframe(
        cls,
        demand_df: pd.DataFrame,
        counts: Mapping[str, int],
        luxury_max_wants_df: Optional[pd.DataFrame] = None,
        minimum_needs_df: Optional[pd.DataFrame] = None,
        utility_values_df: Optional[pd.DataFrame] = None,
        unmet_needs_utility: float = -1e9,
    ):
        if "Name" not in demand_df.columns:
            raise ValueError("demand data must include a 'Name' column")
        if demand_df["Name"].duplicated().any():
            raise ValueError("demand category names must be unique")

        goods = list(demand_df.columns[1:])
        demand_vectors = {
            row["Name"]: row[goods].to_numpy(dtype=float)
            for _, row in demand_df.iterrows()
        }

        def vectors_from_dataframe(profile_df, description):
            if "Name" not in profile_df.columns:
                raise ValueError(
                    "{} must include a 'Name' column".format(description)
                )
            if profile_df["Name"].duplicated().any():
                raise ValueError("{} profile names must be unique".format(description))
            if list(profile_df.columns[1:]) != goods:
                raise ValueError(
                    "{} goods must match the demand data".format(description)
                )
            if set(profile_df["Name"]) != set(demand_vectors):
                raise ValueError(
                    "{} profiles must match the demand profiles".format(description)
                )
            return {
                row["Name"]: row[goods].to_numpy(dtype=float)
                for _, row in profile_df.iterrows()
            }

        luxury_max_wants = None
        if luxury_max_wants_df is not None:
            if "Name" not in luxury_max_wants_df.columns:
                raise ValueError("luxury-want data must include a 'Name' column")
            if luxury_max_wants_df["Name"].duplicated().any():
                raise ValueError("luxury-want profile names must be unique")
            if list(luxury_max_wants_df.columns[1:]) != goods:
                raise ValueError("luxury-want goods must match the needs data")
            luxury_max_wants = {
                row["Name"]: row[goods].to_numpy(dtype=float)
                for _, row in luxury_max_wants_df.iterrows()
            }

        minimum_needs = None
        if minimum_needs_df is not None:
            minimum_needs = vectors_from_dataframe(
                minimum_needs_df,
                "minimum-needs data",
            )

        utility_values = None
        if utility_values_df is not None:
            utility_values = vectors_from_dataframe(
                utility_values_df,
                "utility-value data",
            )

        return cls(
            goods,
            demand_vectors,
            counts,
            luxury_max_wants=luxury_max_wants,
            minimum_needs=minimum_needs,
            utility_values=utility_values,
            unmet_needs_utility=unmet_needs_utility,
        )

    def demands_for_strategy(self, strategy=None):
        if strategy is None:
            strategy = truthful_demand_strategy
        if not callable(strategy):
            raise TypeError("demand strategy must be callable")

        demands = {}
        for profile, needs in self.minimum_needs.items():
            values = np.asarray(strategy(profile, needs.copy()), dtype=float)
            if (
                values.ndim != 1
                or len(values) != len(self.goods)
                or not np.all(np.isfinite(values))
                or np.any(values < 0)
            ):
                raise ValueError(
                    "strategy demand for {!r} must be finite and non-negative "
                    "with one value per good".format(profile)
                )
            demands[profile] = values.copy()
        return demands

    def individual_utility(self, profile: str, received: Sequence[float]):
        if profile not in self.minimum_needs:
            raise KeyError("unknown citizen profile {!r}".format(profile))

        received = np.asarray(received, dtype=float)
        if (
            received.ndim != 1
            or len(received) != len(self.goods)
            or not np.all(np.isfinite(received))
            or np.any(received < 0)
        ):
            raise ValueError("received goods must be finite and non-negative")

        if np.any(received < self.minimum_needs[profile]):
            return self.unmet_needs_utility
        return float(np.dot(self.utility_values[profile], received))

    def validate_luxury_wants(self, luxury_wants=None):
        if luxury_wants is None:
            luxury_wants = self.luxury_max_wants
        if set(luxury_wants) != set(self.demand_vectors):
            raise ValueError("each profile must submit one luxury-want vector")

        validated = {}
        for name, vector in luxury_wants.items():
            values = np.asarray(vector, dtype=float)
            if values.ndim != 1 or len(values) != len(self.goods):
                raise ValueError(
                    "luxury wants for {!r} must contain one value per good".format(name)
                )
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("luxury wants must be finite and non-negative")
            if np.any(values > self.luxury_max_wants[name]):
                raise ValueError(
                    "luxury wants for {!r} exceed the profile limit".format(name)
                )
            validated[name] = values.copy()
        return validated

    def utility(self, profile: str, received: Sequence[float], luxury_wants=None):
        if profile not in self.demand_vectors:
            raise KeyError("unknown citizen profile {!r}".format(profile))

        received = np.asarray(received, dtype=float)
        if (
            received.ndim != 1
            or len(received) != len(self.goods)
            or not np.all(np.isfinite(received))
            or np.any(received < 0)
        ):
            raise ValueError("received goods must be finite and non-negative")

        if luxury_wants is None:
            wants = self.luxury_max_wants[profile]
        else:
            wants = np.asarray(luxury_wants, dtype=float)
            if (
                wants.ndim != 1
                or len(wants) != len(self.goods)
                or not np.all(np.isfinite(wants))
                or np.any(wants < 0)
            ):
                raise ValueError("luxury wants must be finite and non-negative")
            if np.any(wants > self.luxury_max_wants[profile]):
                raise ValueError(
                    "luxury wants for {!r} exceed the profile limit".format(profile)
                )

        needs = self.demand_vectors[profile]
        positive_needs = needs > 0
        if np.any(positive_needs):
            need_satisfaction = float(
                np.min(
                    np.minimum(received[positive_needs], needs[positive_needs])
                    / needs[positive_needs]
                )
            )
        else:
            need_satisfaction = 1.0

        luxury_received = np.minimum(
            np.maximum(received - needs, 0),
            wants,
        )
        luxury_utility = float(np.log1p(luxury_received).sum())
        return need_satisfaction, luxury_utility

    @property
    def total_count(self):
        return sum(self.counts.values())

    def count_vector(self):
        return np.asarray(
            [self.counts[name] for name in self.demand_vectors],
            dtype=float,
        )

    def to_dataframe(self):
        return pd.DataFrame(
            [
                {"Name": name, **dict(zip(self.goods, vector))}
                for name, vector in self.demand_vectors.items()
            ]
        )

    def luxury_max_wants_to_dataframe(self):
        return pd.DataFrame(
            [
                {"Name": name, **dict(zip(self.goods, vector))}
                for name, vector in self.luxury_max_wants.items()
            ]
        )
