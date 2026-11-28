"""
Milestone 2 code requirement: train a model and return predictions for the test set.

The model itself comes from the paper authors' `frm` package. This module only
picks the settings for each variant we compare, runs their training, and hands
the predictions back so we can score them with MS1/metrics.py.

Install the authors' code once, in the same environment:

    pip install "git+https://github.com/helblazer811/Flow-Reasoning-Models.git"

Example:

    from MS2.train_apply import train_apply
    pred = train_apply(method="frm", dataset="sudoku")
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
RUN_ROOT = Path(__file__).resolve().parent / "runs"

# The three variants the milestone asks us to compare.
#
#   "flow"      plain flow matching, no refinement loop
#   "selfcond"  refinement loop, trained the naive way
#   "frm"       refinement loop plus fixed-point forcing
#
# Fixed-point forcing is the authors' second training stage, so "flow" and
# "selfcond" run stage A only and "frm" runs both. Everything else keeps the
# authors' values, so the only thing changing between runs is what we test.
METHODS = ("flow", "selfcond", "frm")
DATASETS = ("sudoku", "maze_unique", "zebra")


def build_config(method, dataset, seed=0, max_steps=None, n_test=None):
    """Load the authors' config for `dataset` and apply our variant's changes."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")

    cfg = yaml.safe_load((CONFIG_DIR / f"{dataset}.yaml").read_text())
    cfg["pipeline"]["seed"] = seed

    self_cond = method != "flow"
    cfg["model"]["self_cond"] = self_cond
    cfg["loss"]["self_cond_prob"] = 0.5 if self_cond else 0.0
    cfg["loss"]["self_forcing_rollout"] = 1.0 if method == "frm" else 0.0

    for section in ("validation", "evaluation"):
        cfg[section]["self_cond"] = self_cond
        if not self_cond:
            # No refinement loop to run, so sample with the plain flow
            # integrator instead of the held-level one.
            cfg[section]["sampler"] = "euler"
            for key in ("held_level", "held_iters", "renoise"):
                cfg[section].pop(key, None)

    if max_steps is not None:
        cfg["pipeline"]["stage_a_steps"] = max_steps
        cfg["pipeline"]["stage_b_steps"] = max_steps
        # A smoke test should run anywhere, so keep sampling short and the
        # batch small. Stage B is memory hungry: it rolls the model out 16
        # times per step, which does not fit on a laptop at batch 128.
        cfg["train"]["local_batch_size"] = min(cfg["train"]["local_batch_size"], 16)
        for section in ("validation", "evaluation"):
            cfg[section]["batch_size"] = min(cfg[section]["batch_size"], 16)
            cfg[section]["steps"] = min(cfg[section].get("steps", 128), 32)
            if "held_iters" in cfg[section]:
                cfg[section]["held_iters"] = min(cfg[section]["held_iters"], 32)
    if n_test is not None:
        cfg["evaluation"]["num_samples"] = n_test
    return cfg


def train(config_path, run_dir, method, data_root=None):
    """Run the authors' training. Returns the checkpoint to predict with."""
    from frm.train import main as frm_train

    argv = ["--config", str(config_path), "--output-dir", str(run_dir)]
    argv += ["--stage", "all" if method == "frm" else "a"]
    if data_root:
        argv += ["--data-root", data_root]
    frm_train(argv)

    stage = run_dir / ("stage_b" if method == "frm" else "stage_a")
    best, final = stage / "best.pt", stage / "final.pt"
    if best.exists():
        return best
    if final.exists():
        return final
    raise FileNotFoundError(f"Training finished but no checkpoint in {stage}")


@torch.no_grad()
def predict(checkpoint, config_path, data_root=None, device=None):
    """Generate solutions for the test split. Returns (pred, solution, clues)."""
    from frm.config import load_config
    from frm.datasets.loading import load_dataset
    from frm.evaluate import load_checkpoint, seed_everything
    from frm.objective import conditional_generate_samples

    cfg = load_config(config_path)
    data, ev = cfg["data"], cfg["evaluation"]
    if data_root:
        data.root = data_root
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    seed_everything(ev.seed)
    model, lut, _ = load_checkpoint(checkpoint, device)
    dataset = load_dataset(
        data, split=ev.split, max_samples=ev.num_samples, seed=ev.subset_seed
    )

    pred, solution, clues = [], [], []
    for start in range(0, len(dataset), ev.batch_size):
        stop = min(start + ev.batch_size, len(dataset))
        batch = torch.stack([dataset[i] for i in range(start, stop)])
        y, mask = batch[:, 0].to(device), batch[:, 1].to(device)
        ids = conditional_generate_samples(
            model,
            y,
            mask,
            lut_a2g=lut,
            num_steps=ev.steps,
            vocab_size=model.vocab_size,
            device=device,
            self_cond=ev.self_cond,
            noise_scale=ev.noise_scale if ev.sampler == "sde" else 0.0,
            held_tau=ev.held_level if ev.sampler == "held_t" else None,
            held_iters=ev.held_iters,
            renoise=ev.renoise,
        )
        pred.append(ids.cpu().numpy())
        solution.append(y.cpu().numpy())
        clues.append(mask.cpu().numpy())
        print(f"  {stop}/{len(dataset)} puzzles", flush=True)

    return tuple(np.concatenate(part) for part in (pred, solution, clues))


def train_apply(
    method="frm",
    dataset="sudoku",
    seed=0,
    run_dir=None,
    max_steps=None,
    n_test=None,
    data_root=None,
    device=None,
    checkpoint=None,
):
    """
    Train a model on `dataset` and return its predictions for the test data.

    method      one of METHODS, see the comment at the top of this file
    dataset     one of DATASETS
    max_steps   shorten both training stages, for smoke tests
    n_test      only predict this many test puzzles
    checkpoint  skip training and predict with an existing checkpoint instead

    Returns an integer array of shape (puzzles, cells), one row per puzzle.
    For Sudoku a row is the 81 cells, left to right and top to bottom.
    The solutions and clue masks are saved alongside it in predictions.npz,
    so the run can be scored later without generating again.
    """
    run_dir = Path(run_dir or RUN_ROOT / f"{dataset}_{method}_seed{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.yaml"
    cfg = build_config(method, dataset, seed, max_steps, n_test)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    if checkpoint is None:
        checkpoint = train(config_path, run_dir, method, data_root)
    print(f"Predicting with {checkpoint}", flush=True)

    pred, solution, clues = predict(checkpoint, config_path, data_root, device)
    np.savez_compressed(
        run_dir / "predictions.npz", pred=pred, solution=solution, clues=clues
    )
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--method", default="frm", choices=METHODS)
    p.add_argument("--dataset", default="sudoku", choices=DATASETS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir")
    p.add_argument("--max-steps", type=int, help="shorten both stages, for smoke tests")
    p.add_argument("--n-test", type=int, help="only predict this many test puzzles")
    p.add_argument("--data-root")
    p.add_argument("--device")
    p.add_argument("--checkpoint", help="skip training, predict with this checkpoint")
    args = p.parse_args()

    pred = train_apply(**vars(args))
    print(f"{len(pred)} predictions saved")


if __name__ == "__main__":
    main()
