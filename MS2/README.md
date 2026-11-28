# Milestone 2 — `train_apply`

Covers the Milestone 2 code requirement: a `train_apply` module that loads the
data, trains the model and returns predictions for the test set.

The model is not ours. The paper authors released their implementation on
18 October 2026, so `train_apply.py` is a thin wrapper around it: it picks the
settings for each variant we compare, runs their training, and hands the
predictions back in a shape we can score with `MS1/metrics.py`.

## Install

The authors' package is not on PyPI, so install it from GitHub into the same
environment:

```bash
pip install "git+https://github.com/helblazer811/Flow-Reasoning-Models.git"
```

It pulls in `torch`, `einops`, `transformers` and `tqdm` itself.

## Use it

```python
from MS2.train_apply import train_apply

pred = train_apply(method="frm", dataset="sudoku")   # (puzzles, 81)
```

Or from the command line:

```bash
python -m MS2.train_apply --method frm --dataset sudoku --seed 0
```

Smoke test first, it runs on a laptop in a couple of minutes and checks the
whole path without training anything real:

```bash
python -m MS2.train_apply --method frm --max-steps 2 --n-test 8 --device cpu
```

## The three variants

These are the three rows the milestone asks us to compare. Fixed-point forcing
is the authors' second training stage, so the first two run stage A only.

| `method` | What it is | Stages | Paper's Sudoku number |
|---|---|---|---|
| `flow` | plain flow matching, no refinement loop | A | 13.1% |
| `selfcond` | refinement loop, trained the naive way | A | 32.6% |
| `frm` | refinement loop plus fixed-point forcing | A, B | 99.2% |

Everything else stays at the authors' values, so the only thing that changes
between runs is what we are actually testing. `--seed` covers the repeats.

`--dataset` takes `sudoku`, `maze_unique` or `zebra`.

## Output

Each run writes to `MS2/runs/<dataset>_<method>_seed<n>/`:

- `config.yaml` — the exact settings used, worth putting in the report appendix
- `stage_a/`, `stage_b/` — checkpoints
- `predictions.npz` — `pred`, `solution` and `clues`, so a run can be scored
  again later without generating from scratch

`train_apply` returns `pred` directly. For Sudoku each row is the 81 cells,
left to right and top to bottom.

## Notes

- `configs/` holds the authors' per-dataset configs, copied unchanged. We only
  override the three settings that define our variants, so the diff between
  what they ran and what we ran stays readable.
- Their Sudoku config says in its own header that it is a *fixed-time* variant
  of fixed-point forcing, not the full-schedule curriculum the paper describes,
  and it runs 100K + 175K steps rather than the paper's 100K + 100K. Worth a
  paragraph in the reproduction section.
- A full Sudoku run is 275K steps and the default evaluation uses 4,096
  refinement steps per puzzle. Budget cluster time accordingly, and use
  `--n-test` while iterating.
- Reminder: jobs go through our own `sbatch` on Hydra, as with Milestone 1.
