"""
Milestone 2 code requirement: train a model and return predictions for the test set.

The model comes from the paper authors' `frm` package. This module picks the
settings for each variant we compare, runs their two-stage training (with model
selection on held-out training puzzles, never on test), and generates the test
predictions so we can score them with MS1/metrics.py.

Install the authors' code once, in the same environment:

    pip install "git+https://github.com/helblazer811/Flow-Reasoning-Models.git"

Example:

    from MS2.train_apply import train_apply
    pred = train_apply(method="frm", dataset="sudoku")
"""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml

MS2_DIR = Path(__file__).resolve().parent
CONFIG_DIR = MS2_DIR / "configs"
RUN_ROOT = MS2_DIR / "runs"

# The three variants the milestone asks us to compare.
#
#   "flow"      plain flow matching: no self-conditioning, Euler sampler
#   "selfcond"  self-conditioning, trained the naive way (the authors' stage A)
#   "frm"       self-conditioning plus fixed-point forcing (stage A, then stage B)
#
# "selfcond" is exactly stage A of "frm", so both share one run directory and one
# training run; "selfcond" predicts with the stage A checkpoint, "frm" with stage B.
METHODS = ("flow", "selfcond", "frm")
DATASETS = ("sudoku", "maze_unique", "zebra")
STAGES = {"flow": ("a",), "selfcond": ("a",), "frm": ("a", "b")}

# Test puzzles are a seeded uniform random sample of the whole test split (the
# head of test.csv is not representative). None means the whole test split.
DEFAULT_N_TEST = {"sudoku": 2000, "maze_unique": None, "zebra": 1024}
TEST_SEED = 0


def build_config(method, dataset, seed=0, max_steps=None):
    """The authors' config for `dataset`, with our variant and protocol changes."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")

    cfg = yaml.safe_load((CONFIG_DIR / f"{dataset}.yaml").read_text())
    cfg["pipeline"]["seed"] = seed

    if method == "flow":
        cfg["model"]["self_cond"] = False
        cfg["loss"]["self_cond_prob"] = 0.0
        cfg["loss"]["self_forcing_rollout"] = 0.0
        for section in ("validation", "evaluation"):
            # No self-conditioning loop to iterate, so sample with the plain
            # flow integrator instead of the held-level refinement.
            cfg[section]["self_cond"] = False
            cfg[section]["sampler"] = "euler"
            for key in ("held_level", "held_iters", "renoise"):
                cfg[section].pop(key, None)

    # The authors validate on the test split and keep the checkpoint with the
    # best val/solved, which selects the model on test puzzles. We validate on
    # training-split puzzles instead. If training already uses the whole train
    # split there is nothing held out, so selection is switched off and the
    # final checkpoint is used.
    cfg["validation"]["split"] = "train"
    if cfg["data"].get("train_max_samples") is None:
        cfg["train"]["save_best_metric"] = None
        cfg["pipeline"]["warm_start"] = "final"

    if max_steps is not None:
        cfg["pipeline"]["stage_a_steps"] = max_steps
        cfg["pipeline"]["stage_b_steps"] = max_steps
        # A smoke test should run anywhere: small batches, short sampling.
        cfg["train"]["local_batch_size"] = min(cfg["train"]["local_batch_size"], 16)
        cfg["pipeline"]["num_workers"] = 0
        for section in ("validation", "evaluation"):
            cfg[section]["batch_size"] = min(cfg[section]["batch_size"], 16)
            cfg[section]["steps"] = min(cfg[section].get("steps", 128), 32)
            if "held_iters" in cfg[section]:
                cfg[section]["held_iters"] = min(cfg[section]["held_iters"], 32)
    return cfg


def _training_part(cfg):
    return {k: v for k, v in cfg.items() if k != "evaluation"}


def _write_config(cfg, run_dir):
    """Write config.yaml; refuse to continue a run with different training settings."""
    path = run_dir / "config.yaml"
    if path.exists():
        old = yaml.safe_load(path.read_text())
        if _training_part(old) != _training_part(cfg):
            raise ValueError(
                f"{path} holds different training settings; use another --run-dir"
            )
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def held_out_validation(cfg, data_root=None, max_tries=20):
    """Move the validation subset until it shares no puzzle with the training subset."""
    from frm.config import DataConfig
    from frm.datasets.loading import load_dataset

    if cfg["data"].get("train_max_samples") is None:
        return 0
    data = DataConfig(**cfg["data"])
    if data_root:
        data.root = data_root
    train = load_dataset(
        data,
        split="train",
        max_samples=data.train_max_samples,
        seed=cfg["pipeline"]["seed"],
    )
    seen = {row.tobytes() for row in train.solutions}
    val = cfg["validation"]
    for _ in range(max_tries):
        ds = load_dataset(
            data, split="train", max_samples=val["num_samples"], seed=val["subset_seed"]
        )
        overlap = sum(row.tobytes() in seen for row in ds.solutions)
        if overlap == 0:
            return val["subset_seed"]
        val["subset_seed"] += 1
    raise RuntimeError(
        "Could not find a validation subset disjoint from training; the train "
        "split is too small for train_max_samples plus validation.num_samples"
    )


def _stage_state(stage_dir):
    """('done', final.pt) | ('resume', last checkpoint) | ('start', None)."""
    final, last = stage_dir / "final.pt", stage_dir / "last.pt"
    if final.exists():
        return "done", final
    if last.exists():
        return "resume", last.resolve()
    steps = sorted(stage_dir.glob("step_*.pt"))
    if steps:
        return "resume", steps[-1]
    return "start", None


def _prune(stage_dir, keep_steps=1):
    """Delete old step checkpoints; keep best/final, last.pt's target and the newest ones."""
    if not stage_dir.is_dir():
        return
    keep = set()
    last = stage_dir / "last.pt"
    if last.is_symlink():
        keep.add(last.resolve().name)
    steps = sorted(stage_dir.glob("step_*.pt"))
    keep.update(p.name for p in steps[-keep_steps:])
    for p in steps:
        if p.name not in keep:
            p.unlink()


def _checkpoint_step(path):
    if path is None or not Path(path).exists():
        return 0
    return int(torch.load(path, map_location="cpu", weights_only=False)["step"])


def train(config_path, run_dir, stages, data_root=None):
    """Run (or continue) the authors' training for `stages`; skips finished ones."""
    from frm.train import main as frm_train

    for stage in stages:
        stage_dir = run_dir / f"stage_{stage}"
        state, ckpt = _stage_state(stage_dir)
        if state == "done":
            continue
        argv = ["--config", str(config_path), "--output-dir", str(run_dir)]
        argv += ["--stage", stage]
        if state == "resume":
            argv += ["--resume", str(ckpt)]
        if data_root:
            argv += ["--data-root", data_root]

        record = {"stage": stage, "start_step": _checkpoint_step(ckpt)}
        t0 = time.time()
        try:
            frm_train(argv)
        finally:
            # Also runs when the job is stopped, so interrupted pieces count too.
            record["seconds"] = round(time.time() - t0, 1)
            _, now = _stage_state(stage_dir)
            record["end_step"] = _checkpoint_step(now)
            record["gpu"] = (
                torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
            )
            with open(run_dir / "timings.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            # Each checkpoint is ~110 MB; only the newest is needed to resume.
            _prune(stage_dir)


def select_checkpoint(run_dir, stage):
    """best.pt (selected on held-out training puzzles) if it exists, else final.pt."""
    stage_dir = Path(run_dir) / f"stage_{stage}"
    for name in ("best.pt", "final.pt"):
        if (stage_dir / name).exists():
            return stage_dir / name
    raise FileNotFoundError(f"No checkpoint in {stage_dir}")


def load_test_set(data, n_test=None, seq_len=None):
    """A uniform random sample of n_test test puzzles (seed TEST_SEED), or all of them."""
    from frm.datasets.loading import load_dataset
    from frm.datasets.sudoku import SudokuExtremeDataset

    if data.dataset == "sudoku":
        # Not balanced by rating, so the difficulty mix is that of the test split.
        return SudokuExtremeDataset(
            root=data.root,
            split="test",
            max_samples=n_test,
            subsample_seed=TEST_SEED,
            balanced_by_rating=False,
        )
    return load_dataset(
        data, split="test", max_samples=n_test, seed=TEST_SEED, seq_len=seq_len
    )


@torch.no_grad()
def predict(checkpoint, cfg, n_test=None, data_root=None, device=None):
    """Generate test solutions. Returns (arrays for predictions.npz, summary dict)."""
    from frm.config import DataConfig, EvalConfig
    from frm.evaluate import load_checkpoint, metrics
    from frm.objective import conditional_generate_samples

    data, ev = DataConfig(**cfg["data"]), EvalConfig(**cfg["evaluation"])
    if data_root:
        data.root = data_root
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model, lut, ck = load_checkpoint(checkpoint, device)
    if ev.self_cond and model.self_embed is None:
        raise ValueError("Evaluation uses self-conditioning but the model has none")
    ds = load_test_set(data, n_test, seq_len=model.config.length)

    pred, solution, clues = [], [], []
    devices = [device.index or 0] if device.type == "cuda" else []
    t0 = time.time()
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(ev.seed)
        for start in range(0, len(ds), ev.batch_size):
            stop = min(start + ev.batch_size, len(ds))
            batch = torch.stack([ds[i] for i in range(start, stop)])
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
            print(f"  {stop}/{len(ds)} puzzles", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - t0

    arrays = {
        "pred": np.concatenate(pred),
        "solution": np.concatenate(solution),
        "clues": np.concatenate(clues).astype(bool),
    }
    for key in ("ratings", "sources"):
        if hasattr(ds, key):
            arrays[key] = np.asarray(getattr(ds, key))
    summary = {
        "checkpoint": str(checkpoint),
        "checkpoint_step": ck.get("step"),
        "evaluation": dict(cfg["evaluation"]),
        "n_test": len(ds),
        "test_sample_seed": TEST_SEED,
        "nfe_per_puzzle": (ev.held_iters if ev.sampler == "held_t" else ev.steps) + 1,
        "sampling_seconds": round(seconds, 2),
        "ms_per_puzzle": round(1000 * seconds / len(ds), 2),
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "metrics": metrics(
            arrays["pred"], arrays["solution"], arrays["clues"], data.dataset
        ),
    }
    return arrays, summary


def train_apply(
    method="frm",
    dataset="sudoku",
    seed=0,
    run_dir=None,
    max_steps=None,
    n_test="default",
    data_root=None,
    device=None,
    checkpoint=None,
    eval_overrides=None,
    tag=None,
):
    """
    Train a model on `dataset` and return its predictions for the test data.

    method          one of METHODS, see the comment at the top of this file
    dataset         one of DATASETS
    seed            training seed
    max_steps       shorten both training stages, for smoke tests
    n_test          number of test puzzles; "default" uses DEFAULT_N_TEST, None all
    checkpoint      skip training and predict with this checkpoint (e.g. the
                    authors' released model)
    eval_overrides  dict of evaluation settings to change, e.g. {"held_iters": 255}
    tag             suffix for the output files, to keep several evaluations apart

    Training continues where an earlier, interrupted call stopped. Model
    selection uses held-out training puzzles only.

    Returns an integer array of shape (puzzles, cells), one row per puzzle.
    For Sudoku a row is the 81 cells, left to right and top to bottom.
    Predictions, solutions, clue masks (and Sudoku ratings and sources) are
    saved in predictions_<method>[_<tag>].npz, metrics and costs in the
    matching summary_*.json.
    """
    if n_test == "default":
        n_test = DEFAULT_N_TEST[dataset]
    if run_dir is None:
        family = "flow" if method == "flow" else "frm"
        if checkpoint is not None:
            family = f"{method}_external"
        run_dir = RUN_ROOT / f"{dataset}_{family}_seed{seed}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_config(method, dataset, seed, max_steps)
    if checkpoint is None:
        held_out_validation(cfg, data_root)
        config_path = _write_config(cfg, run_dir)
        train(config_path, run_dir, STAGES[method], data_root)
        checkpoint = select_checkpoint(run_dir, STAGES[method][-1])
    print(f"Predicting with {checkpoint}", flush=True)

    cfg["evaluation"].update(eval_overrides or {})
    cfg["evaluation"]["num_samples"] = n_test
    arrays, summary = predict(checkpoint, cfg, n_test, data_root, device)
    summary["method"], summary["dataset"], summary["seed"] = method, dataset, seed

    name = method + (f"_{tag}" if tag else "")
    np.savez_compressed(run_dir / f"predictions_{name}.npz", **arrays)
    (run_dir / f"summary_{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["metrics"], indent=2))
    return arrays["pred"]


def _exit_on_sigterm(signum, frame):
    raise SystemExit(128 + signum)


def _parse_override(text):
    key, _, value = text.partition("=")
    return key, yaml.safe_load(value)


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--method", default="frm", choices=METHODS)
    p.add_argument("--dataset", default="sudoku", choices=DATASETS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir")
    p.add_argument("--max-steps", type=int, help="shorten both stages, for smoke tests")
    p.add_argument(
        "--n-test", type=int, help="number of test puzzles (0 = whole test split)"
    )
    p.add_argument("--data-root", help="dataset cache, see MS2/prepare_data.py")
    p.add_argument("--device")
    p.add_argument("--checkpoint", help="skip training, predict with this checkpoint")
    p.add_argument(
        "--eval",
        action="append",
        default=[],
        type=_parse_override,
        metavar="KEY=VALUE",
        help="evaluation override, e.g. --eval held_iters=255 (repeatable)",
    )
    p.add_argument("--tag", help="suffix for the output files")
    args = vars(p.parse_args())
    n_test = args.pop("n_test")
    args["n_test"] = "default" if n_test is None else (n_test or None)
    args["eval_overrides"] = dict(args.pop("eval"))

    # SLURM stops jobs with SIGTERM; turn it into an exception so the timing
    # record in train() still runs.
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    pred = train_apply(**args)
    print(f"{len(pred)} predictions saved")


if __name__ == "__main__":
    main()
