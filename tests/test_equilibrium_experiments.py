import unittest
import csv
import tempfile
import io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from experiments.equilibrium_experiments import (
    _completed_evaluation_keys,
    _deviation_mix,
    _integer_compositions,
    _strategy_metrics,
    _summarize_deviations,
    main,
)
from planning.population import CitizenPopulation


class EquilibriumExperimentTests(unittest.TestCase):
    def test_parallel_runs_match_serial_results(self):
        with tempfile.TemporaryDirectory() as directory:
            output_paths = []
            for workers in (1, 2):
                output_dir = Path(directory) / "workers-{}".format(workers)
                output_paths.append(output_dir / "deviation_payoffs.csv")
                arguments = [
                    "equilibrium_experiments",
                    "--grid-step",
                    "1",
                    "--ticks",
                    "1",
                    "--seeds",
                    "7",
                    "--investments",
                    "0.51",
                    "--strategies",
                    "truthful,inflate_all_10pct",
                    "--output-dir",
                    str(output_dir),
                    "--noisy",
                    "--workers",
                    str(workers),
                ]
                with patch("sys.argv", arguments), redirect_stdout(io.StringIO()):
                    main()

            serial_results = pd.read_csv(output_paths[0])
            parallel_results = pd.read_csv(output_paths[1])

        pd.testing.assert_frame_equal(serial_results, parallel_results)

    def test_completed_evaluation_keys_load_partial_resume_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory) / "deviation_payoffs.csv"
            with raw_path.open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=[
                        "mixture_id",
                        "seed",
                        "investment",
                        "mutant_strategy",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "mixture_id": "mix-0051",
                        "seed": 0,
                        "investment": 0.6,
                        "mutant_strategy": "truthful",
                    }
                )

            keys = _completed_evaluation_keys(raw_path)

        self.assertIn(
            ("mix-0051", 0, 0.6, "truthful"),
            keys,
        )

    def test_resume_rejects_a_different_allocation_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory) / "deviation_payoffs.csv"
            with raw_path.open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=[
                        "mixture_id",
                        "seed",
                        "investment",
                        "mutant_strategy",
                        "allocation_policy",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "mixture_id": "mix-0001",
                        "seed": 0,
                        "investment": 0.6,
                        "mutant_strategy": "truthful",
                        "allocation_policy": "joint",
                    }
                )

            with self.assertRaisesRegex(ValueError, "requested needs_first"):
                _completed_evaluation_keys(
                    raw_path,
                    allocation_policy="needs_first_standardized_luxury",
                )

    def test_quarter_grid_covers_all_126_six_strategy_mixes(self):
        compositions = list(_integer_compositions(4, 6))

        self.assertEqual(len(compositions), 126)
        self.assertEqual(len(set(compositions)), 126)
        self.assertTrue(all(sum(composition) == 4 for composition in compositions))

    def test_unilateral_probe_replaces_one_class_member(self):
        resident_shares = {"truthful": 0.5, "inflate": 0.5}

        probe_mix = _deviation_mix(
            resident_shares,
            mutant_strategy="truthful",
            probe_share=1 / 65,
        )

        self.assertAlmostEqual(sum(probe_mix.values()), 1.0)
        self.assertAlmostEqual(probe_mix["truthful"], 33 / 65)
        self.assertAlmostEqual(probe_mix["inflate"], 32 / 65)

    def test_strategy_payoffs_are_citizen_weighted_per_investment(self):
        population = CitizenPopulation(
            goods=["food"],
            demand_vectors={"a1": [1], "a2": [1], "b1": [1]},
            counts={"a1": 1, "a2": 3, "b1": 2},
            minimum_needs={"a1": [1], "a2": [1], "b1": [1]},
            utility_values={"a1": [1], "a2": [1], "b1": [1]},
        )
        simulation = pd.DataFrame(
            [
                {
                    "investment": 0.51,
                    "private_utility__a1": 2,
                    "private_utility__a2": 4,
                    "private_utility__b1": 5,
                    "private_needs_met__a1": True,
                    "private_needs_met__a2": False,
                    "private_needs_met__b1": True,
                    "private_need_fulfillment__a1": 0.5,
                    "private_need_fulfillment__a2": 0.25,
                    "private_need_fulfillment__b1": 1.0,
                }
            ]
        )

        metrics = _strategy_metrics(
            simulation,
            population,
            {"a1": "a", "a2": "a", "b1": "b"},
        )

        self.assertAlmostEqual(metrics[0.51]["a"]["private_utility"], 3.5)
        self.assertAlmostEqual(metrics[0.51]["a"]["needs_satisfaction"], 0.25)
        self.assertAlmostEqual(metrics[0.51]["a"]["need_fulfillment"], 0.3125)
        self.assertAlmostEqual(metrics[0.51]["b"]["private_utility"], 5.0)

    def test_grid_summary_marks_mixes_within_regret_tolerance(self):
        rows = []
        regrets = {
            "mix-0001": {"a": [0.1, -0.1], "b": [-0.2, 0.2]},
            "mix-0002": {"a": [0.5, 0.5], "b": [-0.1, -0.1]},
        }
        for mixture_id, by_strategy in regrets.items():
            for strategy, values in by_strategy.items():
                for seed, regret in enumerate(values):
                    rows.append(
                        {
                            "mixture_id": mixture_id,
                            "investment": 0.51,
                            "mutant_strategy": strategy,
                            "seed": seed,
                            "deviation_regret": regret,
                            "mutant_private_utility": regret + 10,
                            "resident_private_utility": 10,
                            "baseline_share__a": 0.5,
                            "baseline_share__b": 0.5,
                        }
                    )

        _, summary = _summarize_deviations(
            pd.DataFrame(rows),
            strategies=["a", "b"],
            nash_tolerance=0.0,
        )
        candidates = summary.set_index("mixture_id")["approximate_nash"]

        self.assertTrue(candidates["mix-0001"])
        self.assertFalse(candidates["mix-0002"])
        self.assertAlmostEqual(
            summary.set_index("mixture_id").loc[
                "mix-0001",
                "maximum_mean_deviation_regret",
            ],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
