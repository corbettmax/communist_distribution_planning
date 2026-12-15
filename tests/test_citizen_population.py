import math
import os
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

from planning.core import full_matrix
from planning.population import CitizenPopulation
from experiments.run_economy import (
    _advance_luxury_wants,
    generate_data,
    _need_fulfillment_growth,
    _need_growth_threshold_met,
    _luxury_request_fulfilled,
    _next_luxury_request_rate,
    plan_tick,
)


class CitizenPopulationTests(unittest.TestCase):
    def test_full_matrix_adds_many_profile_columns_without_fragmentation_warning(self):
        names = ["profile {}".format(index) for index in range(120)]
        production_df = pd.DataFrame([{"Type": "food", "Output": 0}])
        demand_df = pd.DataFrame({"Name": names, "food": np.ones(len(names))})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", pd.errors.PerformanceWarning)
            matrix, result_df = full_matrix(production_df, demand_df, 1)

        self.assertFalse(
            any(
                issubclass(warning.category, pd.errors.PerformanceWarning)
                for warning in caught
            )
        )
        self.assertEqual(
            result_df.columns.tolist(),
            ["Type"] + names + ["Output"],
        )
        self.assertEqual(result_df["Type"].tolist(), ["food"] + names)
        self.assertTrue(np.allclose(result_df.loc[0, names].to_numpy(dtype=float), 1))
        self.assertEqual(matrix.shape, (len(names) + 1, len(names) + 1))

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

    def test_strategy_demands_can_differ_from_private_needs_by_profile(self):
        population = CitizenPopulation(
            goods=["food", "medicine"],
            demand_vectors={"high-value": [1, 1], "low-value": [1, 1]},
            counts={"high-value": 1, "low-value": 1},
            minimum_needs={
                "high-value": [2, 1],
                "low-value": [1, 1],
            },
            utility_values={
                "high-value": [4, 1],
                "low-value": [1, 3],
            },
        )

        truthful_demands = population.demands_for_strategy()
        self.assertEqual(truthful_demands["high-value"].tolist(), [2, 1])
        self.assertEqual(truthful_demands["low-value"].tolist(), [1, 1])
        self.assertIsNot(
            truthful_demands["high-value"],
            population.demands_for_strategy()["high-value"],
        )

        strategy_demands = population.demands_for_strategy(
            lambda profile, needs: needs * (2 if profile == "high-value" else 0.5)
        )
        self.assertEqual(strategy_demands["high-value"].tolist(), [4, 2])
        self.assertEqual(strategy_demands["low-value"].tolist(), [0.5, 0.5])
        self.assertEqual(
            population.individual_utility("high-value", [2, 1]),
            9,
        )
        self.assertEqual(
            population.individual_utility("low-value", [1, 1]),
            4,
        )

    def test_loads_private_needs_and_values_from_profile_dataframes(self):
        population = CitizenPopulation.from_dataframe(
            demand_df=pd.DataFrame(
                [{"Name": "citizens", "food": 1, "medicine": 1}]
            ),
            counts={"citizens": 1},
            minimum_needs_df=pd.DataFrame(
                [{"Name": "citizens", "food": 2, "medicine": 1}]
            ),
            utility_values_df=pd.DataFrame(
                [{"Name": "citizens", "food": 4, "medicine": 1}]
            ),
        )

        self.assertEqual(
            population.individual_utility("citizens", [2, 1]),
            9,
        )

    def test_individual_utility_penalizes_any_unmet_minimum_need(self):
        population = CitizenPopulation(
            goods=["food", "medicine"],
            demand_vectors={"citizens": [1, 1]},
            counts={"citizens": 1},
            minimum_needs={"citizens": [2, 1]},
            utility_values={"citizens": [4, 1]},
        )

        self.assertEqual(
            population.individual_utility("citizens", [2, 0.99]),
            -1e9,
        )
        self.assertEqual(
            population.individual_utility("citizens", [2, 1]),
            9,
        )

    def test_tracks_cumulative_luxury_fulfillment_by_profile_and_good(self):
        population = CitizenPopulation(
            goods=["food", "medicine"],
            demand_vectors={"citizens": [1, 1]},
            counts={"citizens": 3},
        )

        population.record_luxury_fulfillment("citizens", [0.2, 0.1])
        population.record_luxury_fulfillment("citizens", [0.1, 0.3])

        np.testing.assert_allclose(
            population.total_luxuries_fulfilled["citizens"].tolist(),
            [0.9, 1.2],
        )

        population.reset_luxury_fulfillment_totals()
        np.testing.assert_allclose(
            population.total_luxuries_fulfilled["citizens"].tolist(),
            [0.0, 0.0],
        )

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

    def test_planner_plans_luxury_demand_alongside_minimum_needs(self):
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
            luxury_request_rates={"citizens": 0.01},
        )
        received = result[4].loc[0, "food"]

        self.assertAlmostEqual(received, 1.005, places=5)
        self.assertAlmostEqual(result[3], 1)
        self.assertLess(result[0][1], 3)

    def test_planner_scales_luxury_and_minimum_demand_together_when_short(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"citizens": [1]},
            counts={"citizens": 1},
            luxury_max_wants={"citizens": [1]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.1, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.1005],
            io_coeff_functions=None,
            luxury_request_rates={"citizens": 0.01},
        )

        self.assertEqual(result[6].loc[0, "Workers accepted"], 1)
        self.assertEqual(result[6].loc[0, "Workers refused"], 0)
        self.assertGreater(result[4].loc[0, "food"], 1)
        self.assertLess(result[4].loc[0, "food"], 1.01)
        self.assertGreater(result[0][1], 0)

    def test_planner_scales_all_profiles_demand_equally_when_short(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"low request": [0.5], "high request": [0.5]},
            counts={"low request": 1, "high request": 1},
            luxury_max_wants={"low request": [0.1], "high request": [200]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.1, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.25],
            io_coeff_functions=None,
            luxury_wants={"low request": [0.1], "high request": [200]},
            luxury_request_rates={"low request": 0.01, "high request": 0.01},
        )

        received = result[4].set_index("Name")
        self.assertAlmostEqual(
            received.loc["low request", "food"] / 0.501,
            received.loc["high request", "food"] / 2.5,
        )
        accepted = result[6].set_index("Name")
        self.assertEqual(accepted.loc["low request", "Workers accepted"], 1)
        self.assertEqual(accepted.loc["high request", "Workers accepted"], 1)
        self.assertEqual(accepted["Workers refused"].sum(), 0)
        self.assertLessEqual(result[0][1], 0.25 + 1e-6)

    def test_planner_scales_minimum_and_luxury_demand_with_same_priority(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"non-requester": [0.1], "requesters": [0.1]},
            counts={"non-requester": 1, "requesters": 2},
            luxury_max_wants={"non-requester": [0], "requesters": [100]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.01, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.021],
            io_coeff_functions=None,
            luxury_wants={"non-requester": [0], "requesters": [100]},
            luxury_request_rates={"non-requester": 0.01, "requesters": 0.01},
        )

        accepted = result[6].set_index("Name")
        received = result[4].set_index("Name")
        self.assertEqual(accepted.loc["requesters", "Workers accepted"], 2)
        self.assertEqual(accepted.loc["requesters", "Workers refused"], 0)
        self.assertEqual(accepted.loc["non-requester", "Workers accepted"], 1)
        self.assertAlmostEqual(
            received.loc["requesters", "food"] / 1.1,
            received.loc["non-requester", "food"] / 0.1,
        )
        self.assertLessEqual(result[0][1], 0.021 + 1e-6)

    def test_needs_first_policy_fulfills_needs_before_luxury_requests(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"high luxury cap": [0.5], "low luxury cap": [0.5]},
            counts={"high luxury cap": 1, "low luxury cap": 1},
            luxury_max_wants={"high luxury cap": [1], "low luxury cap": [0.2]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.1, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.1],
            io_coeff_functions=None,
            luxury_request_rates={"high luxury cap": 1, "low luxury cap": 1},
            allocation_policy="needs_first_standardized_luxury",
        )

        received = result[4].set_index("Name")
        self.assertAlmostEqual(received.loc["high luxury cap", "food"], 0.5)
        self.assertAlmostEqual(received.loc["low luxury cap", "food"], 0.5)

    def test_needs_first_policy_standardizes_per_capita_luxury_requests(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"first": [0.5], "second": [0.5]},
            counts={"first": 1, "second": 1},
            luxury_max_wants={"first": [0.6], "second": [0.6]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.1, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.12],
            io_coeff_functions=None,
            luxury_wants={
                "first": [0.6],
                "second": [0.1],
            },
            luxury_request_rates={"first": 1, "second": 1},
            allocation_policy="needs_first_standardized_luxury",
        )

        adjusted_wants = result[6].set_index("Name")
        received = result[4].set_index("Name")
        self.assertAlmostEqual(adjusted_wants.loc["first", "food"], 0.6)
        self.assertAlmostEqual(adjusted_wants.loc["second", "food"], 0.6)
        self.assertAlmostEqual(received.loc["first", "food"], 0.6, places=5)
        self.assertAlmostEqual(received.loc["second", "food"], 0.6, places=5)

    def test_all_goods_policy_standardizes_per_capita_needs(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"high need": [0.5], "low need": [0.1]},
            counts={"high need": 1, "low need": 3},
            luxury_max_wants={"high need": [0.2], "low need": [0.2]},
        )
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.1, "Lb(food)": 0, "Output": 0},
            ]
        )

        result = plan_tick(
            production_df,
            population,
            ub=[10, 0.12],
            io_coeff_functions=None,
            luxury_request_rates={"high need": 0, "low need": 0},
            allocation_policy="needs_first_standardized_all_goods",
        )

        received = result[4].set_index("Name")
        standardized_need = (0.5 * 1 + 0.1 * 3) / 4
        self.assertAlmostEqual(received.loc["high need", "food"], standardized_need)
        self.assertAlmostEqual(received.loc["low need", "food"], standardized_need)

    def test_needs_first_does_not_make_overstated_essential_claims_truthful(self):
        production_df = pd.DataFrame(
            [
                {"Type": "food", "food": 0, "Lb(food)": 0, "Output": 0},
                {"Type": "Lb(food)", "food": 0.1, "Lb(food)": 0, "Output": 0},
            ]
        )

        def private_utility(reporter_claim):
            population = CitizenPopulation(
                goods=["food"],
                demand_vectors={
                    "reporter": [reporter_claim],
                    "neighbor": [1],
                },
                counts={"reporter": 1, "neighbor": 1},
                minimum_needs={"reporter": [1], "neighbor": [1]},
                luxury_max_wants={"reporter": [0], "neighbor": [0]},
                utility_values={"reporter": [1], "neighbor": [1]},
            )
            result = plan_tick(
                production_df,
                population,
                ub=[10, 0.21],
                io_coeff_functions=None,
                allocation_policy="needs_first_standardized_luxury",
            )
            reporter_receipt = result[4].loc[
                result[4]["Name"] == "reporter",
                "food",
            ].iloc[0]
            return population.individual_utility("reporter", [reporter_receipt])

        truthful_utility = private_utility(1)
        inflated_utility = private_utility(1.2)

        self.assertGreater(inflated_utility, truthful_utility)

    def test_luxury_good_is_made_from_separate_industry_good(self):
        production_df = pd.read_csv("data/village/production.csv")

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

    def test_luxury_request_rate_increments_on_fulfillment_and_resets_on_a_miss(self):
        initial_rate = 0
        increment = 0.000001 / 100

        self.assertAlmostEqual(_next_luxury_request_rate(initial_rate, True, True), increment)
        self.assertAlmostEqual(_next_luxury_request_rate(increment, True, True), 2 * increment)
        self.assertEqual(_next_luxury_request_rate(0.5, False, False), 0.5)
        self.assertEqual(_next_luxury_request_rate(0.5, True, False), initial_rate)
        self.assertEqual(_next_luxury_request_rate(1.0, True, True), 1.0)
        self.assertFalse(
            _luxury_request_fulfilled(
                np.array([5e-10]),
                np.array([0]),
                needs_fulfilled=True,
                active=True,
            )
        )
        self.assertTrue(
            _luxury_request_fulfilled(
                np.array([5e-10]),
                np.array([5e-10]),
                needs_fulfilled=True,
                active=True,
            )
        )
        self.assertTrue(
            _luxury_request_fulfilled(
                np.array([0]),
                np.array([0]),
                needs_fulfilled=False,
                active=True,
            )
        )

    def test_simulation_csv_includes_per_tick_luxury_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = os.path.join(directory, "ticks.csv")
            generate_data(noise=False, csv=output_path, n_ticks=4)
            results = pd.read_csv(output_path)

        self.assertIn("luxury_requested_total__Luxury Good", results.columns)
        self.assertIn("luxury_fulfilled_total__Luxury Good", results.columns)
        self.assertIn("luxury_fulfillment_rate__total__Luxury Good", results.columns)
        self.assertIn(
            "luxury_fulfillment_rate__profile__Profile 1",
            results.columns,
        )
        self.assertIn(
            "luxury_fulfillment_rate__citizen_weighted_mean",
            results.columns,
        )
        self.assertIn("luxury_fulfillment_rate__minimum_profile", results.columns)
        self.assertIn(
            "luxury_fulfilled_cumulative__Profile 1__Luxury Good",
            results.columns,
        )
        self.assertIn("wants_change_next_tick__Profile 1", results.columns)
        self.assertIn("wants_increase_ticks__Profile 2", results.columns)
        self.assertIn("luxury_threshold_met__Profile 1", results.columns)
        self.assertIn("need_fulfillment_growth__Profile 1", results.columns)
        self.assertIn("luxury_request_active__Profile 1", results.columns)
        self.assertIn("luxury_request_rate__Profile 1", results.columns)
        self.assertIn("luxury_request_rate_next__Profile 1", results.columns)
        self.assertTrue(
            results["luxury_fulfillment_rate__total__Luxury Good"]
            .between(0, 1)
            .all()
        )
        for column in (
            "luxury_fulfillment_rate__profile__Profile 1",
            "luxury_fulfillment_rate__citizen_weighted_mean",
            "luxury_fulfillment_rate__minimum_profile",
        ):
            self.assertTrue(results[column].dropna().between(0, 1).all())
            self.assertTrue(results[column].isna().any())
        reported_rates = results[
            [
                "luxury_fulfillment_rate__citizen_weighted_mean",
                "luxury_fulfillment_rate__minimum_profile",
            ]
        ].dropna()
        self.assertTrue(
            (
                reported_rates["luxury_fulfillment_rate__citizen_weighted_mean"]
                >= reported_rates["luxury_fulfillment_rate__minimum_profile"]
            ).all()
        )
        for _, run in results.groupby("investment"):
            run = run.sort_values("tick")
            np.testing.assert_allclose(
                run["luxury_fulfilled_cumulative__Profile 1__Luxury Good"],
                run["luxury_fulfilled_total__Profile 1__Luxury Good"].cumsum(),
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
            0,
        )
        self.assertAlmostEqual(
            first_investment_ticks.iloc[2]["luxury_request_rate__Profile 1"],
            0,
        )
        self.assertAlmostEqual(
            first_investment_ticks.iloc[2]["luxury_request_rate_next__Profile 1"],
            0.000001 / 100,
        )
        self.assertAlmostEqual(
            first_investment_ticks.iloc[3][
                "luxury_requested_per_citizen__Profile 1__Luxury Good"
            ],
            0.005 * (0.000001 / 100),
        )
        self.assertAlmostEqual(
            first_investment_ticks.iloc[3]["luxury_request_rate_next__Profile 1"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
