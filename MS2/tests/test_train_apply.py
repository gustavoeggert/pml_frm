import tempfile
import unittest
from pathlib import Path

import numpy as np

from MS2.train_apply import (
    _prune,
    _stage_state,
    _write_config,
    build_config,
    held_out_validation,
)
from MS2.prepare_data import prepare_sudoku

try:
    import frm  # noqa: F401
    HAVE_FRM = True
except ImportError:
    HAVE_FRM = False


class TestBuildConfig(unittest.TestCase):

    def test_flow_has_no_self_conditioning(self):
        cfg = build_config("flow", "sudoku")
        self.assertFalse(cfg["model"]["self_cond"])
        self.assertEqual(cfg["loss"]["self_cond_prob"], 0.0)
        self.assertEqual(cfg["loss"]["self_forcing_rollout"], 0.0)
        self.assertEqual(cfg["evaluation"]["sampler"], "euler")

    def test_frm_keeps_the_authors_loss(self):
        # The maze recipe rolls out half of the rows; it must not be forced to 1.
        self.assertEqual(build_config("frm", "maze_unique")["loss"]["self_forcing_rollout"], 0.5)
        self.assertEqual(build_config("frm", "sudoku")["loss"]["fixed_level"], 0.4)

    def test_selfcond_and_frm_share_training_settings(self):
        self.assertEqual(build_config("selfcond", "sudoku"), build_config("frm", "sudoku"))

    def test_model_selection_never_uses_test(self):
        for dataset in ("sudoku", "maze_unique"):
            self.assertEqual(build_config("frm", dataset)["validation"]["split"], "train")
        # Maze trains on the whole train split: nothing held out, so no selection.
        maze = build_config("frm", "maze_unique")
        self.assertIsNone(maze["train"]["save_best_metric"])
        self.assertEqual(maze["pipeline"]["warm_start"], "final")
        self.assertEqual(build_config("frm", "sudoku")["train"]["save_best_metric"], "val/solved")


class TestRunDirectory(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def touch(self, *names):
        for name in names:
            (self.dir / name).write_bytes(b"")

    def test_stage_state(self):
        self.assertEqual(_stage_state(self.dir), ("start", None))
        self.touch("step_00005000.pt", "step_00010000.pt")
        self.assertEqual(_stage_state(self.dir), ("resume", self.dir / "step_00010000.pt"))
        self.touch("final.pt")
        self.assertEqual(_stage_state(self.dir)[0], "done")

    def test_prune_keeps_what_resume_and_selection_need(self):
        self.touch("step_00005000.pt", "step_00010000.pt", "step_00015000.pt", "best.pt")
        try:
            (self.dir / "last.pt").symlink_to("step_00015000.pt")
        except OSError:
            self.skipTest("symlinks not permitted here")
        _prune(self.dir)
        self.assertEqual(
            sorted(p.name for p in self.dir.iterdir()),
            ["best.pt", "last.pt", "step_00015000.pt"],
        )
        self.assertEqual(_stage_state(self.dir)[1].name, "step_00015000.pt")

    def test_prune_keeps_newest_step(self):
        self.touch("step_00005000.pt", "step_00010000.pt", "final.pt")
        _prune(self.dir)
        self.assertEqual(
            sorted(p.name for p in self.dir.iterdir()), ["final.pt", "step_00010000.pt"]
        )

    def test_config_change_is_refused(self):
        cfg = build_config("frm", "sudoku")
        _write_config(cfg, self.dir)
        cfg["evaluation"]["held_iters"] = 255  # evaluation may differ
        _write_config(cfg, self.dir)
        cfg["loss"]["fixed_level"] = 0.3
        with self.assertRaises(ValueError):
            _write_config(cfg, self.dir)


@unittest.skipUnless(HAVE_FRM, "needs the authors' frm package")
class TestPrepareData(unittest.TestCase):

    def test_existing_cache_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            cache = Path(root) / "sudoku_extreme"
            cache.mkdir()
            existing = cache / "test.npz"
            existing.write_bytes(b"existing cache")
            with self.assertRaises(FileExistsError):
                prepare_sudoku(root, max_rows=1)
            self.assertEqual(existing.read_bytes(), b"existing cache")
            self.assertFalse((cache / "train.npz").exists())


@unittest.skipUnless(HAVE_FRM, "needs the authors' frm package")
class TestTestSet(unittest.TestCase):

    def test_sudoku_test_set_is_a_random_sample(self):
        from frm.config import DataConfig
        from MS2.train_apply import load_test_set

        n = 5000
        # Sorted file: the head holds only easy puzzles.
        ratings = np.sort(np.random.default_rng(0).integers(0, 200, n)).astype(np.int32)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "sudoku_extreme"
            out.mkdir()
            np.savez_compressed(
                out / "test.npz",
                solutions=np.ones((n, 81), dtype=np.uint8),
                clue_mask=np.zeros((n, 81), dtype=np.uint8),
                ratings=ratings,
                sources=np.array(["x"] * n),
            )
            data = DataConfig(dataset="sudoku", root=root)
            a = load_test_set(data, n_test=500)
            b = load_test_set(data, n_test=500)
        np.testing.assert_array_equal(a.ratings, b.ratings)  # reproducible
        self.assertGreater(a.ratings.max(), ratings[499])    # not the head
        self.assertAlmostEqual(a.ratings.mean(), ratings.mean(), delta=10)


@unittest.skipUnless(HAVE_FRM, "needs the authors' frm package")
class TestHeldOutValidation(unittest.TestCase):

    def test_validation_disjoint_from_training(self):
        rng = np.random.default_rng(0)
        n = 20000
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "sudoku_extreme"
            out.mkdir()
            np.savez_compressed(
                out / "train.npz",
                solutions=rng.integers(1, 10, (n, 81), dtype=np.uint8),
                clue_mask=rng.integers(0, 2, (n, 81), dtype=np.uint8),
                ratings=rng.choice([0, 10, 30, 80], n).astype(np.int32),
                sources=np.array(["x"] * n),
            )
            cfg = build_config("frm", "sudoku")
            # Same proportions as the real split: subsets tiny against each difficulty bucket.
            cfg["data"]["train_max_samples"] = 100
            cfg["validation"]["num_samples"] = 20
            seed = held_out_validation(cfg, data_root=root)

            from frm.config import DataConfig
            from frm.datasets.loading import load_dataset
            data = DataConfig(**cfg["data"])
            data.root = root
            train = load_dataset(data, split="train", max_samples=100, seed=0)
            val = load_dataset(data, split="train", max_samples=20, seed=seed)
            seen = {r.tobytes() for r in train.solutions}
            self.assertFalse(any(r.tobytes() in seen for r in val.solutions))


if __name__ == "__main__":
    unittest.main()
