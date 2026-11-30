from numbers import Integral
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


class CitizenPopulation:
    def __init__(
        self,
        goods: Sequence[str],
        demand_vectors: Mapping[str, Sequence[float]],
        counts: Mapping[str, int],
        luxury_max_wants: Mapping[str, Sequence[float]] = None,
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

        if not any(self.counts.values()):
            raise ValueError("the population must contain at least one citizen")

    @classmethod
    def from_dataframe(
        cls,
        demand_df: pd.DataFrame,
        counts: Mapping[str, int],
        luxury_max_wants_df: pd.DataFrame = None,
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

        return cls(goods, demand_vectors, counts, luxury_max_wants)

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
