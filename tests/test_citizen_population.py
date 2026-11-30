import math
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from citizen_population import CitizenPopulation
from selviaria import (
    _advance_luxury_wants,
    generate_data,
    _need_fulfillment_growth,
    _need_growth_threshold_met,
    plan_tick,
)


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

    def test_utility_uses_received_goods_and_respects_luxury_caps(self):
        population = CitizenPopulation(
            goods=["food", "medicine"],
            demand_vectors={"citizens": [2, 1]},
            counts={"citizens": 1},
            luxury_max_wants={"citizens": [1, 2]},
        )

        utility = population.utility(
            "citizens",
            received=[3, 2],
            luxury_wants=[1, 1],
        )

        self.assertEqual(utility[0], 1)
        self.assertAlmostEqual(utility[1], 2 * math.log(2))

    def test_rejects_luxury_wants_above_profile_limit(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"citizens": [1]},
            counts={"citizens": 1},
            luxury_max_wants={"citizens": [0.5]},
        )

        with self.assertRaisesRegex(ValueError, "exceed the profile limit"):
            population.validate_luxury_wants({"citizens": [0.6]})

    def test_planner_satisfies_needs_before_luxury_and_may_leave_labor_unused(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"citizens": [1]},
            counts={"citizens": 1},
            luxury_max_wants={"citizens": [0.5]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.5, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 3],
            io_coeff_functions=None,
        )
        received = result[4].loc[0, "food"]

        self.assertAlmostEqual(received, 1.5, places=5)
        self.assertAlmostEqual(result[3], 1)
        self.assertLess(result[0][1], 3)

    def test_planner_reduces_luxury_requests_to_fit_limited_labor(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"citizens": [1]},
            counts={"citizens": 1},
            luxury_max_wants={"citizens": [1]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.5, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.25],
            io_coeff_functions=None,
        )

        self.assertAlmostEqual(result[4].loc[0, "food"], 0.5, places=5)
        self.assertAlmostEqual(result[3], 0.5, places=5)
        self.assertLessEqual(result[0][1], 0.25 + 1e-6)
        self.assertAlmostEqual(result[6].loc[0, "food"], 0, places=5)

    def test_planner_scales_luxury_requests_to_available_surplus(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"citizens": [1]},
            counts={"citizens": 1},
            luxury_max_wants={"citizens": [1]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.5, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.75],
            io_coeff_functions=None,
        )

        self.assertAlmostEqual(result[4].loc[0, "food"], 1.5, places=5)
        self.assertAlmostEqual(result[6].loc[0, "food"], 0.5, places=5)
        self.assertAlmostEqual(result[0][1], 0.75, places=5)

    def test_luxury_good_is_made_from_separate_industry_good(self):
        production_df = pd.read_csv("data/selviaria.csv")

        luxury_row = production_df.loc[
            production_df["Type"] == "Luxury Good"
        ].iloc[0]
        industry_row = production_df.loc[
            production_df["Type"] == "Luxury Industry Good"
        ].iloc[0]

        self.assertGreater(luxury_row["Luxury Industry Good"], 0)
        self.assertGreater(industry_row["Lb(Luxury Industry Good)"], 0)
        self.assertIn("Luxury Industry Good", production_df.columns)

    def test_need_fulfillment_must_grow_by_one_percent_to_meet_threshold(self):
        self.assertAlmostEqual(_need_fulfillment_growth(0.51, 0.5), 0.02)
        self.assertTrue(_need_growth_threshold_met(0.51, 0.5))
        self.assertFalse(_need_growth_threshold_met(0.504, 0.5))
        self.assertFalse(_need_growth_threshold_met(0.5, None))
        self.assertTrue(_need_growth_threshold_met(0.01, 0))

    def test_luxury_wants_are_requested_only_when_the_threshold_was_met(self):
        updated, next_request, direction = _advance_luxury_wants(
            current=np.array([0.0]),
            maximum=np.array([0.05]),
            step=np.array([0.005]),
            threshold_met=True,
            fulfilled_last_two=False,
        )

        self.assertAlmostEqual(updated[0], 0.005)
        self.assertAlmostEqual(next_request[0], 0.005)
        self.assertEqual(direction, "increase")

    def test_luxury_wants_are_removed_and_latent_demand_decreases(self):
        updated, next_request, direction = _advance_luxury_wants(
            current=np.array([0.005]),
            maximum=np.array([0.05]),
            step=np.array([0.005]),
            threshold_met=False,
            fulfilled_last_two=True,
        )

        self.assertEqual(updated[0], 0)
        self.assertEqual(next_request[0], 0)
        self.assertEqual(direction, "decrease")

    def test_luxury_wants_grow_only_after_two_fully_fulfilled_cycles(self):
        updated, next_request, direction = _advance_luxury_wants(
            current=np.array([0.005]),
            maximum=np.array([0.05]),
            step=np.array([0.005]),
            threshold_met=True,
            fulfilled_last_two=True,
        )

        self.assertAlmostEqual(updated[0], 0.01)
        self.assertAlmostEqual(next_request[0], 0.01)
        self.assertEqual(direction, "increase")

    def test_simulation_csv_includes_per_tick_luxury_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = os.path.join(directory, "ticks.csv")
            generate_data(noise=False, csv=output_path, n_ticks=3)
            results = pd.read_csv(output_path)

        self.assertIn("luxury_requested_total__Luxury Good", results.columns)
        self.assertIn("luxury_fulfilled_total__Luxury Good", results.columns)
        self.assertIn("luxury_fulfillment_rate__total__Luxury Good", results.columns)
        self.assertIn("wants_change_next_tick__Profile 1", results.columns)
        self.assertIn("wants_increase_ticks__Profile 2", results.columns)
        self.assertIn("luxury_threshold_met__Profile 1", results.columns)
        self.assertIn("need_fulfillment_growth__Profile 1", results.columns)
        self.assertIn("luxury_request_active__Profile 1", results.columns)
        self.assertTrue(
            results["luxury_fulfillment_rate__total__Luxury Good"]
            .between(0, 1)
            .all()
        )
        first_investment_ticks = results[results["investment"] == 0.51].sort_values(
            "tick"
        )
        self.assertFalse(
            first_investment_ticks.iloc[0]["luxury_threshold_met__Profile 1"]
        )
        self.assertTrue(
            first_investment_ticks.iloc[1]["luxury_threshold_met__Profile 1"]
        )
        self.assertFalse(
            first_investment_ticks.iloc[1]["luxury_request_active__Profile 1"]
        )
        self.assertTrue(
            first_investment_ticks.iloc[2]["luxury_request_active__Profile 1"]
        )
        self.assertAlmostEqual(
            first_investment_ticks.iloc[2][
                "luxury_requested_per_citizen__Profile 1__Luxury Good"
            ],
            0.005,
        )


if __name__ == "__main__":
    unittest.main()
