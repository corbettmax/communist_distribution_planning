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

        if not any(self.counts.values()):
            raise ValueError("the population must contain at least one citizen")

    @classmethod
    def from_dataframe(cls, demand_df: pd.DataFrame, counts: Mapping[str, int]):
        if "Name" not in demand_df.columns:
            raise ValueError("demand data must include a 'Name' column")
        if demand_df["Name"].duplicated().any():
            raise ValueError("demand category names must be unique")

        goods = list(demand_df.columns[1:])
        demand_vectors = {
            row["Name"]: row[goods].to_numpy(dtype=float)
            for _, row in demand_df.iterrows()
        }
        return cls(goods, demand_vectors, counts)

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
