import unittest

import numpy as np
import pandas as pd

from planning.population import CitizenPopulation
from experiments.market_selviaria import _fairness_metrics, _market_allocation


class MarketSelviariaTests(unittest.TestCase):
    def setUp(self):
        self.population = CitizenPopulation(
            goods=["Luxury Good"],
            demand_vectors={"A": [0], "B": [0]},
            counts={"A": 2, "B": 1},
            luxury_max_wants={"A": [1], "B": [0.2]},
        )
        self.production = pd.DataFrame(
            [
                {
                    "Type": "Luxury Good",
                    "Luxury Good": 0,
                    "Lb(Luxury Good)": 0,
                    "Output": 0,
                },
                {
                    "Type": "Lb(Luxury Good)",
                    "Luxury Good": 0.5,
                    "Lb(Luxury Good)": 0,
                    "Output": 0,
                },
            ]
        )
        self.wants = {"A": np.array([1.0]), "B": np.array([0.2])}
        self.request_rates = {"A": 1.0, "B": 1.0}

    def test_equal_income_demand_respects_caps_and_clears_feasible_supply(self):
        result = _market_allocation(
            self.production,
            self.population,
            np.array([1.5, 0.8]),
            None,
            self.wants,
            self.request_rates,
        )

        allocation = result[4].set_index("Name")
        self.assertAlmostEqual(result[6], 0.65, places=7)
        self.assertAlmostEqual(allocation.loc["A", "Luxury Good"], 0.65)
        self.assertAlmostEqual(allocation.loc["B", "Luxury Good"], 0.2)
        self.assertLessEqual(result[0][0], 1.5 + 1e-10)
        self.assertLessEqual(result[0][1], 0.8 + 1e-10)

    def test_equal_income_allocation_is_envy_free_and_proportional(self):
        metrics = _fairness_metrics(
            self.population,
            {"A": np.array([0.65]), "B": np.array([0.2])},
        )

        self.assertEqual(metrics["envying_citizens"], 0)
        self.assertEqual(metrics["envy_pairs"], 0)
        self.assertEqual(metrics["equal_share_proportional_citizens"], 3)


if __name__ == "__main__":
    unittest.main()
