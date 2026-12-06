import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from MS2 import analyze


def _write_run(root, run, name, summary, pred, sol, clues, ratings, sources):
    d = root / run
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"predictions_{name}.npz", pred=pred, solution=sol, clues=clues,
                        ratings=ratings, sources=sources)
    (d / f"summary_{name}.json").write_text(json.dumps(summary))


class TestAnalyze(unittest.TestCase):

    def test_wilson_and_mcnemar(self):
        lo, hi = analyze.wilson(50, 100)
        self.assertAlmostEqual(lo, 0.4038, 3)
        self.assertAlmostEqual(hi, 0.5962, 3)
        assert analyze.wilson(0, 10)[0] == 0.0
        assert analyze.mcnemar_p(0, 0) == 1.0
        assert abs(analyze.mcnemar_p(0, 6) - 2 / 64) < 1e-12

    def test_plots_separate_samplers_and_do_not_pool_seed_intervals(self):
        results = pd.DataFrame([
            {"run": "seed0", "variant": "selfcond", "sampler": sampler, "nfe": nfe,
             "exact": value, "exact_lo": value - 0.01, "exact_hi": value + 0.01}
            for sampler, nfe, value in [
                ("held_t", 16, 0.1), ("held_t", 4096, 0.2),
                ("euler", 128, 0.3), ("euler", 4096, 0.4)]
        ])
        ratings = pd.DataFrame([
            {"tag": "", "variant": "selfcond", "run": f"seed{i}",
             "band": "0-1", "n": 100, "exact": value}
            for i, value in enumerate([0.2, 0.4])
        ])
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(Axes, "errorbar") as errorbar:
                analyze.plot_tradeoff(results, Path(tmp) / "tradeoff.png")
                self.assertEqual(errorbar.call_count, 2)
                labels = [call.kwargs["label"] for call in errorbar.call_args_list]
                self.assertTrue(any("held_t" in label for label in labels))
                self.assertTrue(any("euler" in label for label in labels))
            with mock.patch.object(Axes, "errorbar") as errorbar:
                analyze.plot_by_rating(ratings, Path(tmp) / "rating.png")
                errorbar.assert_not_called()

    def test_main_builds_tables_and_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._main(Path(tmp))

    def _main(self, tmp_path):
        rng = np.random.default_rng(0)
        n = 60
        sol = rng.integers(1, 10, size=(n, 81))
        clues = rng.random((n, 81)) < 0.3
        ratings = np.repeat([0, 10, 30, 80], n // 4)
        sources = np.array(["a", "b"] * (n // 2))
        good = sol.copy()
        bad = np.where(clues, sol, 0)
        bad[n // 2:] = sol[n // 2:]  # second half solved

        runs = tmp_path / "runs"
        for run, name, pred, ckpt in [
            ("sudoku_frm_seed0", "frm", good, "runs/sudoku_frm_seed0/stage_b/best.pt"),
            ("sudoku_frm_seed0", "selfcond", good, "runs/sudoku_frm_seed0/stage_a/best.pt"),
            ("sudoku_frm_seed0", "selfcond_euler4096", bad, "runs/sudoku_frm_seed0/stage_a/best.pt"),
            ("sudoku_frm_seed0", "frm_nfe256", bad, "runs/sudoku_frm_seed0/stage_b/best.pt"),
            ("pretrained", "frm", good, "/home/x/frm_models/sudoku/model.pt"),
        ]:
            method = name.split("_")[0]
            nfe = 257 if name.endswith("256") else 4096
            _write_run(runs, run, name, {"method": method, "dataset": "sudoku", "seed": 0, "checkpoint": ckpt,
                                         "nfe_per_puzzle": nfe, "ms_per_puzzle": 1.0},
                       pred, sol, clues, ratings, sources)
        (runs / "sudoku_frm_seed0" / "timings.jsonl").write_text(
            '{"stage": "a", "start_step": 0, "seconds": 3600, "end_step": 10, "gpu": "A100"}\n'
            '{"stage": "b", "start_step": 0, "seconds": 7200, "end_step": 5, "gpu": "A100"}\n')

        out = tmp_path / "out"
        with mock.patch.object(sys, "argv", ["analyze", "--runs-dir", str(runs), "--out-dir", str(out)]):
            analyze.main()

        res = pd.read_csv(out / "results.csv")
        exact = dict(zip(res["run"] + ":" + res["variant"] + ":" + res["tag"].fillna(""), res["exact"]))
        assert exact == {"sudoku_frm_seed0:frm:": 1.0, "sudoku_frm_seed0:selfcond:": 0.5,
                         "sudoku_frm_seed0:selfcond:heldt4096": 1.0,
                         "sudoku_frm_seed0:frm:nfe256": 0.5, "pretrained:frm_authors:": 1.0}
        paired = pd.read_csv(out / "paired.csv")
        row = paired[(paired["a"] == "pretrained:frm") & (paired["b"] == "sudoku_frm_seed0:frm")].iloc[0]
        assert (row["a_only"], row["b_only"], row["p_mcnemar"]) == (0, 0, 1.0)
        assert "sudoku_frm_seed0:selfcond_euler4096" in set(paired["a"]) | set(paired["b"])
        assert len(paired) == 3  # tagged evaluations are not paired
        costs = pd.read_csv(out / "costs.csv")
        assert costs["gpu_hours"].tolist() == [1.0, 2.0]
        assert (out / "source_by_rating.csv").is_file()  # all cells here are below MIN_CELL
        for f in ("by_rating.png", "inference_tradeoff.png", "examples_frm.png", "examples_selfcond.png"):
            assert (out / f).is_file()


if __name__ == "__main__":
    unittest.main()
