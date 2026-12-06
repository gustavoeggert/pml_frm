"""Compare Sudoku stage-A model depths on held-out training puzzles."""

import argparse
import json
import signal
from pathlib import Path

import torch

from MS2.train_apply import (
    RUN_ROOT,
    _exit_on_sigterm,
    _write_config,
    build_config,
    held_out_validation,
    train,
)


def experiment_config(blocks, steps, seed):
    if blocks < 1 or steps < 1:
        raise ValueError("blocks and steps must be positive")
    cfg = build_config("selfcond", "sudoku", seed=seed)
    cfg["model"]["n_blocks"] = blocks
    cfg["pipeline"]["stage_a_steps"] = steps
    cfg["train"]["save_best_metric"] = None
    cfg["validation"]["sampler"] = "euler"
    cfg["validation"]["steps"] = 127
    return cfg


def run_experiment(cfg, data_root, run_dir):
    """Train stage A and evaluate its final checkpoint on the validation subset."""
    from frm.config import DataConfig, EvalConfig
    from frm.datasets.loading import load_dataset
    from frm.evaluate import evaluate_dataset, load_checkpoint

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    held_out_validation(cfg, data_root)
    config_path = _write_config(cfg, run_dir)
    train(config_path, run_dir, ("a",), data_root)

    checkpoint = run_dir / "stage_a" / "final.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, lut, saved = load_checkpoint(checkpoint, device)
    data = DataConfig(**cfg["data"])
    data.root = data_root
    val = EvalConfig(**cfg["validation"])
    ds = load_dataset(data, split=val.split, max_samples=val.num_samples,
                      seed=val.subset_seed, seq_len=model.config.length)
    scores = evaluate_dataset(model, ds, val, lut, "sudoku", device)
    result = {
        "dataset": "sudoku",
        "split": "train",
        "subset": "held-out validation, balanced by rating",
        "validation_seed": val.subset_seed,
        "training_seed": cfg["pipeline"]["seed"],
        "n_blocks": cfg["model"]["n_blocks"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint": str(checkpoint),
        "checkpoint_step": saved["step"],
        "sampler": val.sampler,
        "nfe_per_puzzle": val.steps + 1,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "metrics": scores,
    }
    (run_dir / "depth_experiment.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--run-dir")
    args = parser.parse_args()
    cfg = experiment_config(args.blocks, args.steps, args.seed)
    run_dir = args.run_dir or RUN_ROOT / (
        f"depth_sudoku_blocks{args.blocks}_steps{args.steps}_seed{args.seed}"
    )
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    run_experiment(cfg, args.data_root, run_dir)


if __name__ == "__main__":
    main()
