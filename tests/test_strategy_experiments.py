import unittest

import numpy as np

from experiments.run_economy import (
    _load_strategy_population,
    _need_progress_for_strategy,
    _private_need_fulfillment,
    _population_with_strategy,
    _population_with_strategy_mix,
    _strategy_definitions,
)


class StrategyExperimentTests(unittest.TestCase):
    def test_partial_private_need_fulfillment_measures_the_weakest_essential(self):
        self.assertAlmostEqual(
            _private_need_fulfillment([2, 1, 0], [1.5, 1, 20]),
            0.75,
        )

    def test_strategy_progress_uses_private_receipts_not_reported_fulfillment(self):
        progress, needs_met = _need_progress_for_strategy(
            "underreport_raw_good_10pct",
            reported_need_fulfillment=1.0,
            private_need_fulfillment=0.4,
            private_needs_met=False,
        )

        self.assertEqual(progress, 0.4)
        self.assertFalse(needs_met)

    def test_strategy_fixture_loads_twenty_equally_weighted_classes(self):
        population = _load_strategy_population()

        self.assertEqual(len(population.demand_vectors), 20)
        self.assertEqual(population.total_count, 1300)
        self.assertEqual(set(population.demand_vectors), set(population.utility_values))
        self.assertEqual(
            set(population.demand_vectors),
            set(population.minimum_needs),
        )

    def test_strategy_reports_change_claims_but_keep_private_needs(self):
        base_population = _load_strategy_population()
        strategies = {
            name: (strategy, luxury_policy)
            for name, strategy, luxury_policy in _strategy_definitions(
                base_population
            )
        }
        strategy_population = _population_with_strategy(
            base_population,
            strategies["underreport_raw_good_10pct"][0],
        )

        for profile in base_population.demand_vectors:
            np.testing.assert_allclose(
                strategy_population.demand_vectors[profile][0],
                base_population.minimum_needs[profile][0] * 0.9,
            )
            np.testing.assert_array_equal(
                strategy_population.minimum_needs[profile],
                base_population.minimum_needs[profile],
            )
            np.testing.assert_array_equal(
                strategy_population.utility_values[profile],
                base_population.utility_values[profile],
            )

    def test_inflate_all_20pct_reports_every_need_twenty_percent_higher(self):
        base_population = _load_strategy_population()
        strategies = {
            name: (strategy, luxury_policy)
            for name, strategy, luxury_policy in _strategy_definitions(
                base_population
            )
        }
        strategy_population = _population_with_strategy(
            base_population,
            strategies["inflate_all_20pct"][0],
        )

        for profile in base_population.demand_vectors:
            np.testing.assert_allclose(
                strategy_population.demand_vectors[profile],
                base_population.minimum_needs[profile] * 1.2,
            )
            np.testing.assert_array_equal(
                strategy_population.minimum_needs[profile],
                base_population.minimum_needs[profile],
            )

    def test_luxury_claim_strategy_starts_at_each_class_cap(self):
        base_population = _load_strategy_population()
        strategies = {
            name: (strategy, luxury_policy)
            for name, strategy, luxury_policy in _strategy_definitions(
                base_population
            )
        }
        strategy, luxury_policy = strategies["claim_luxury_caps"]
        population = _population_with_strategy(base_population, strategy)

        self.assertEqual(luxury_policy, "maximum")
        for profile in population.demand_vectors:
            np.testing.assert_array_equal(
                population.luxury_max_wants[profile],
                base_population.luxury_max_wants[profile],
            )

    def test_strategy_mix_splits_profiles_without_changing_private_values(self):
        base_population = _load_strategy_population()
        mixed_population, strategies, luxury_policies = (
            _population_with_strategy_mix(
                base_population,
                {"truthful": 0.5, "inflate_all_10pct": 0.5},
            )
        )

        self.assertEqual(mixed_population.total_count, base_population.total_count)
        self.assertEqual(
            sum(
                mixed_population.counts[profile]
                for profile, strategy in strategies.items()
                if strategy == "truthful"
            ),
            base_population.total_count // 2,
        )
        self.assertEqual(
            sum(
                mixed_population.counts[profile]
                for profile, strategy in strategies.items()
                if strategy == "inflate_all_10pct"
            ),
            base_population.total_count // 2,
        )
        self.assertEqual(set(strategies), set(mixed_population.demand_vectors))
        self.assertEqual(set(luxury_policies), set(mixed_population.demand_vectors))
        for mixed_profile, strategy_name in strategies.items():
            source_profile = mixed_profile.rsplit("::", 1)[0]
            np.testing.assert_array_equal(
                mixed_population.minimum_needs[mixed_profile],
                base_population.minimum_needs[source_profile],
            )
            np.testing.assert_array_equal(
                mixed_population.utility_values[mixed_profile],
                base_population.utility_values[source_profile],
            )
            expected_multiplier = 1.0 if strategy_name == "truthful" else 1.1
            np.testing.assert_allclose(
                mixed_population.demand_vectors[mixed_profile],
                base_population.minimum_needs[source_profile]
                * expected_multiplier,
            )

    def test_strategy_mix_keeps_luxury_policy_per_cohort(self):
        base_population = _load_strategy_population()
        _, strategies, luxury_policies = _population_with_strategy_mix(
            base_population,
            {"truthful": 2 / 3, "claim_luxury_caps": 1 / 3},
        )

        self.assertEqual(set(strategies), set(luxury_policies))
        for profile, strategy_name in strategies.items():
            expected_policy = (
                "maximum" if strategy_name == "claim_luxury_caps" else "adaptive"
            )
            self.assertEqual(luxury_policies[profile], expected_policy)

    def test_strategy_mix_rejects_unknown_strategies_and_invalid_shares(self):
        population = _load_strategy_population()
        with self.assertRaisesRegex(ValueError, "unknown strategy"):
            _population_with_strategy_mix(population, {"unknown": 1.0})
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            _population_with_strategy_mix(population, {"truthful": 0.9})


if __name__ == "__main__":
    unittest.main()
