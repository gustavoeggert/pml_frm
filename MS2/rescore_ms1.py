"""
Score a saved MS1 model on the same random test sample that MS2 uses.

MS1 was evaluated on the first rows of test.csv, which are not representative.
This re-scores it on the seeded random sample from MS2.train_apply, so MS1 and
FRM results can be compared directly:

    python -m MS2.rescore_ms1 --run-dir ~/MS1/results/run_more_data_long --data-root ~/frm_data
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from MS1.model import Model
from MS2.train_apply import DEFAULT_N_TEST, RUN_ROOT, TEST_SEED, load_test_set


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--run-dir", required=True, help="MS1 run folder with model.pt")
    p.add_argument("--data-root", required=True)
    p.add_argument("--n-test", type=int, default=DEFAULT_N_TEST["sudoku"])
    p.add_argument("--out-dir")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=500)
    args = p.parse_args()

    from frm.config import DataConfig
    from frm.evaluate import metrics

    run_dir = Path(args.run_dir).expanduser()
    ckpt = torch.load(run_dir / "model.pt", map_location=args.device)
    a = ckpt["args"]
    model = Model(a["d_model"], a["n_heads"], a["n_layers"], a["n_steps"],
                  peer_attention=not a["global_attention"]).to(args.device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds = load_test_set(DataConfig(dataset="sudoku", root=args.data_root), args.n_test)
    solution = ds.solutions
    clues = ds.clue_masks.astype(bool)
    puzzles = np.where(clues, solution, 0)

    pred = []
    t0 = time.time()
    for start in range(0, len(puzzles), args.batch_size):
        X = torch.as_tensor(puzzles[start:start + args.batch_size], device=args.device)
        pred.append(model.predict(X).cpu().numpy())
    seconds = time.time() - t0
    pred = np.concatenate(pred)

    out_dir = Path(args.out_dir or RUN_ROOT / f"ms1_{run_dir.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "predictions_ms1.npz", pred=pred, solution=solution,
                        clues=clues, ratings=ds.ratings, sources=ds.sources)
    summary = {
        "checkpoint": str(run_dir / "model.pt"),
        "method": "ms1",
        "n_test": len(pred),
        "test_sample_seed": TEST_SEED,
        "sampling_seconds": round(seconds, 2),
        "ms_per_puzzle": round(1000 * seconds / len(pred), 2),
        "device": args.device,
        "metrics": metrics(pred, solution, clues, "sudoku"),
    }
    (out_dir / "summary_ms1.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
