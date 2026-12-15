import tempfile
import unittest
from pathlib import Path

import pandas as pd

from plotting.experiment_results import generate_plots


class ExperimentResultsPlotTests(unittest.TestCase):
    def test_equilibrium_results_include_strategy_mix_heatmap(self):
        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory) / "results"
            run_dir = results_dir / "equilibrium" / "test-run"
            run_dir.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "mixture_id": "mix-0001",
                        "investment": 0.5,
                        "mutant_strategy": "truthful",
                        "deviation_regret": 0.0,
                    }
                ]
            ).to_csv(run_dir / "deviation_payoffs.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "mixture_id": "mix-0001",
                        "investment": 0.5,
                        "baseline_share__truthful": 0.25,
                        "baseline_share__inflate": 0.75,
                        "maximum_mean_deviation_regret": 0.0,
                        "approximate_nash": True,
                    }
                ]
            ).to_csv(run_dir / "equilibrium_grid_summary.csv", index=False)

            generated = generate_plots(results_dir, Path(directory) / "plots")

            heatmap = Path(directory) / "plots" / "equilibrium-test-run-mixes.png"
            self.assertIn(heatmap, generated)
            self.assertTrue(heatmap.is_file())


if __name__ == "__main__":
    unittest.main()
