import unittest

import pandas as pd

from citizen_population import CitizenPopulation


class CitizenPopulationTests(unittest.TestCase):
    def test_stores_demand_vectors_with_their_counts(self):
        population = CitizenPopulation(
            goods=["food", "medicine"],
            demand_vectors={
                "needy": [2, 1],
                "less needy": [1, 0],
                "more needy": [3, 2],
            },
            counts={"needy": 10, "less needy": 20, "more needy": 5},
        )

        self.assertEqual(population.total_count, 35)
        self.assertEqual(population.count_vector().tolist(), [10.0, 20.0, 5.0])
        self.assertEqual(
            population.to_dataframe().to_dict("records"),
            [
                {"Name": "needy", "food": 2.0, "medicine": 1.0},
                {"Name": "less needy", "food": 1.0, "medicine": 0.0},
                {"Name": "more needy", "food": 3.0, "medicine": 2.0},
            ],
        )

    def test_builds_population_from_demand_dataframe(self):
        demand_df = pd.DataFrame(
            [
                {"Name": "needy", "food": 2, "medicine": 1},
                {"Name": "less needy", "food": 1, "medicine": 0},
            ]
        )

        population = CitizenPopulation.from_dataframe(
            demand_df,
            {"needy": 10, "less needy": 20},
        )

        self.assertEqual(population.total_count, 30)
        self.assertEqual(population.demand_vectors["needy"].tolist(), [2.0, 1.0])

    def test_requires_a_count_for_each_demand_vector(self):
        with self.assertRaisesRegex(ValueError, "exactly one citizen count"):
            CitizenPopulation(
                goods=["food"],
                demand_vectors={"needy": [2], "less needy": [1]},
                counts={"needy": 10},
            )


if __name__ == "__main__":
    unittest.main()
