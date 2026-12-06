import tempfile
import unittest
from pathlib import Path

import numpy as np

from MS2.depth_experiment import experiment_config, run_experiment

try:
    import frm  # noqa: F401
    HAVE_FRM = True
except ImportError:
    HAVE_FRM = False


class TestDepthConfig(unittest.TestCase):
    def test_depths_are_matched_except_for_block_count(self):
        small = experiment_config(3, 20000, 0)
        baseline = experiment_config(7, 20000, 0)
        self.assertEqual(small["model"].pop("n_blocks"), 3)
        self.assertEqual(baseline["model"].pop("n_blocks"), 7)
        self.assertEqual(small, baseline)
        self.assertEqual(small["train"]["local_batch_size"], 128)
        self.assertEqual(small["validation"]["split"], "train")
        self.assertEqual(small["validation"]["sampler"], "euler")
        self.assertIsNone(small["train"]["save_best_metric"])

    def test_rejects_invalid_depth_or_steps(self):
        for blocks, steps in [(0, 100), (3, 0)]:
            with self.assertRaises(ValueError):
                experiment_config(blocks, steps, 0)


@unittest.skipUnless(HAVE_FRM, "needs the authors' frm package")
class TestDepthExperiment(unittest.TestCase):
    def test_training_and_validation_without_test_data(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "sudoku_extreme"
            cache.mkdir()
            np.savez_compressed(
                cache / "train.npz",
                solutions=rng.integers(1, 10, (2000, 81), dtype=np.uint8),
                clue_mask=rng.integers(0, 2, (2000, 81), dtype=np.uint8),
                ratings=rng.choice([0, 10, 30, 80], 2000).astype(np.int32),
                sources=np.array(["x"] * 2000),
            )
            cfg = experiment_config(1, 1, 0)
            cfg["model"].update(hidden_size=32, cond_dim=32, n_heads=4)
            cfg["data"]["train_max_samples"] = 20
            cfg["pipeline"]["num_workers"] = 0
            cfg["train"].update(local_batch_size=2, val_every=0, save_every=0)
            cfg["validation"].update(num_samples=10, batch_size=2, steps=2)
            result = run_experiment(cfg, str(root), root / "run")
            self.assertEqual(result["checkpoint_step"], 1)
            self.assertEqual(result["metrics"]["n_samples"], 10)
            self.assertEqual(result["split"], "train")
            self.assertEqual(result["nfe_per_puzzle"], 3)
            self.assertGreater(result["parameters"], 0)
            self.assertTrue((root / "run" / "depth_experiment.json").is_file())
            self.assertFalse((cache / "test.npz").exists())


if __name__ == "__main__":
    unittest.main()
