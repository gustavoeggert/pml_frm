"""
Build the dataset cache the authors' code reads, so training never downloads.

Sudoku-Extreme is converted from our CSVs (the same files MS1 used), Maze-Unique
is downloaded from Hugging Face, so run this once on a node with internet:

    python -m MS2.prepare_data --data-root ~/frm_data
    python -m MS2.prepare_data --data-root data/frm --csv-dir data/sudoku_extreme_full --max-rows 5000

Then pass the same --data-root to MS2.train_apply.
"""

import argparse
from pathlib import Path

import numpy as np

HYDRA_CSV_DIR = Path("/home/space/datasets/sudoku_extreme")
LOCAL_CSV_DIR = Path(__file__).resolve().parents[1] / "data" / "sudoku_extreme_full"


def prepare_sudoku(data_root, csv_dir=None, max_rows=None):
    from frm.datasets.sudoku import _parse_csv

    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be positive")
    csv_dir = Path(csv_dir or (HYDRA_CSV_DIR if HYDRA_CSV_DIR.is_dir() else LOCAL_CSV_DIR))
    out_dir = Path(data_root) / "sudoku_extreme"
    for split in ("train", "test"):
        if (out_dir / f"{split}.npz").exists():
            raise FileExistsError(
                f"{out_dir / f'{split}.npz'} already exists; choose a different data root"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        csv_path = csv_dir / f"{split}.csv"
        if max_rows:
            # Head of the file only, for quick local tests.
            small = out_dir / f"_{split}_head.csv"
            with open(csv_path, encoding="utf-8-sig") as src, open(small, "w") as dst:
                for i, line in enumerate(src):
                    if i > max_rows:
                        break
                    dst.write(line)
            csv_path = small
        solutions, clue_mask, ratings, sources = _parse_csv(csv_path)
        np.savez_compressed(
            out_dir / f"{split}.npz",
            solutions=solutions,
            clue_mask=clue_mask,
            ratings=ratings,
            sources=sources,
        )
        if max_rows:
            csv_path.unlink()
        print(f"sudoku {split}: {len(solutions):,} puzzles -> {out_dir / f'{split}.npz'}")


def prepare_maze(data_root):
    from frm.datasets.maze_unique import download_maze_unique

    for split in ("train", "test"):
        print(f"maze_unique {split}: {download_maze_unique(data_root, split)}")


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--data-root", required=True)
    p.add_argument("--csv-dir", help="folder with Sudoku-Extreme train.csv and test.csv")
    p.add_argument("--max-rows", type=int, help="keep only the first rows (local tests)")
    p.add_argument("--datasets", nargs="+", choices=["sudoku", "maze_unique"],
                   default=["sudoku", "maze_unique"])
    args = p.parse_args()
    if "sudoku" in args.datasets:
        prepare_sudoku(args.data_root, args.csv_dir, args.max_rows)
    if "maze_unique" in args.datasets:
        prepare_maze(args.data_root)


if __name__ == "__main__":
    main()
