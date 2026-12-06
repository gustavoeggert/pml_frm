# Milestone 2: training and evaluation

`train_apply` wraps the authors' FRM implementation. It trains a model and
returns test predictions; `--checkpoint` instead evaluates existing weights.
The checkpoint-only mode is a reference, not a training run.

## Setup

Install the project's requirements and the authors' package at the revision
used by `pml.def`:

```bash
pip install -r requirements.txt
pip install "git+https://github.com/helblazer811/Flow-Reasoning-Models.git@eb13b400a28516be62f578526e75d38da58bf825"
python -m unittest discover -s MS2/tests -v
```

For Hydra, rebuild the Apptainer image from the repository root, for example
`apptainer build pml-ms2.sif pml.def`. Follow the cluster's build policy; the
build needs network access and enough disk space. The image must be available
on compute nodes.

## Data preparation

Prepare data on an appropriate node with internet access, not in a training
job. Sudoku is converted from MS1's CSVs; Maze downloads the official EqR data.
The cache format and downloads are from the authors' package.

```bash
python -m MS2.prepare_data --data-root "$HOME/frm_data"
```

Use `--csv-dir` if the Sudoku CSVs are elsewhere. The command refuses to
overwrite an existing Sudoku cache. For a small local test, use a **separate**
root and `--max-rows 100000 --datasets sudoku`; never use a truncated cache
for an experiment. A clean validation subset may not be found in smaller
caches. The full cache needs substantial memory and disk during preparation.
Zebra is supported by the wrapper but not by this preparation command.

## Local use

```python
from MS2.train_apply import train_apply
pred = train_apply(method="frm", dataset="sudoku", data_root="path/to/cache")
```

```bash
python -m MS2.train_apply --method frm --dataset sudoku --seed 0 --data-root "$HOME/frm_data"
python -m MS2.train_apply --method frm --dataset sudoku --max-steps 2 --n-test 8 --device cpu --data-root "$HOME/frm_data" --run-dir MS2/runs/smoke
```

`--device` controls prediction; the upstream trainer chooses its own device.
`--max-steps` changes the training configuration and is only for smoke tests.
Use a separate run directory for each distinct training configuration.

## Hydra

Submit from the repository root. Set `CONTAINER` to the rebuilt image and
`DATA_ROOT` to the prepared cache, both accessible inside the container.

```bash
export CONTAINER="$HOME/pml-ms2.sif" DATA_ROOT="$HOME/frm_data"
sbatch --partition=gpu-test --time=00:20:00 --export=ALL,MS2_MAX_STEPS=2,MS2_N_TEST=8 MS2/run_train.sbatch sudoku frm 0
sbatch MS2/run_train.sbatch sudoku frm 0
sbatch MS2/run_train.sbatch sudoku flow 0
sbatch MS2/run_train.sbatch maze_unique frm 0
```

The script sends a termination signal shortly before the time limit. If a
new checkpoint was written, it submits the next segment, up to 10 segments
(`MS2_MAX_SEGMENTS`). Failures and segments without checkpoint progress are
not automatically retried. Re-submissions use `MS2_TIME_LIMIT` (default
`02:00:00`) and the current partition; set that variable if overriding the
job time. The smoke configuration has a separate run directory. Check Slurm
logs and job status; Slurm signal delivery and resubmission must be verified
on Hydra before relying on them for long runs.

To resume manually after a failure or the segment limit, submit the same
command with the same data, settings and run directory. Training resumes from
the latest saved checkpoint, so work since the last checkpoint can be lost.
Do not run two jobs against the same directory simultaneously. After each
segment, older step checkpoints are deleted; `best.pt`, `final.pt` and the
newest step checkpoint are kept.

## Variants and protocol

| Method | Training |
|---|---|
| `flow` | Stage A without self-conditioning, Euler sampling |
| `selfcond` | Stage A with self-conditioning |
| `frm` | Stage A followed by fixed-point forcing in stage B |

`selfcond` and `frm` share a run directory. Run `frm` first, then `selfcond`
with the same dataset and seed to evaluate its stage-A checkpoint without
retraining. Do not submit those two commands simultaneously. The Sudoku
recipe uses fixed-time FPF and 100K + 175K training steps; its default
evaluation uses 4,096 model evaluations per puzzle.

Sudoku checkpoint selection uses a validation sample from the training split,
checked for overlap with the selected training solutions. Maze uses the full
training split and selects the final checkpoint instead; its training-split
validation is only a monitor. The authors' Sudoku recipe draws its 1,000
training puzzles (and the validation sample) balanced across difficulty
buckets, so the training mix differs from the test mix on purpose.

Test puzzles are a uniform random sample of the whole test split with a fixed
seed (`TEST_SEED`), 2,000 for Sudoku by default, so every method is scored on
the same puzzles. `--n-test 0` uses the whole split. No test result is used
for model selection.

Each run stores its configuration, checkpoints, `timings.jsonl`, and
`predictions_<method>.npz` containing predictions, solutions, clue masks and,
for Sudoku, ratings and sources. `summary_<method>.json` contains metrics,
sampling time and NFE. For inference sweeps, use `--eval held_iters=255`
and `--tag depth255` to keep outputs separate. `--checkpoint` skips training.

The authors' README reports Sudoku-Lite, not the full Sudoku-Extreme test
score. Document the evaluation set and sampling protocol when comparing
results with the paper or released checkpoint.

## Small depth experiment

`python -m MS2.depth_experiment --blocks 3 --data-root "$HOME/frm_data"`
trains a short Sudoku stage-A model; repeat with `--blocks 7` for the
matched baseline. Both default to seed 0, 20,000 steps, the same training
data and batch size, and a 128-NFE Euler validation sampler. The final
checkpoint is evaluated on 256 held-out training puzzles, balanced by rating;
the test split is not used. Each configuration has its own run directory
and saves `depth_experiment.json` and `timings.jsonl`. The experiment does
not train or evaluate stage B, and one seed does not establish seed stability.
Use `--steps` and `--seed` to make separate matched experiments if needed.
The completed 3- and 7-block runs, including validation metrics and timings,
are stored in `MS2/runs/depth_sudoku_blocks{3,7}_steps20000_seed0/`.
They ran on different GPUs, so their training times are not directly comparable.

## Analysis

After copying the run folders from Hydra into `MS2/runs`, build the report
tables and figures with:

```
python -m MS2.analyze --runs-dir MS2/runs --out-dir MS2/figures
```

The completed Sudoku and Maze raw results (predictions, summaries,
configurations and timing logs) are included in Git, so the analysis can
also be regenerated from a fresh clone. Checkpoints (`.pt` files), smoke
runs and unfinished experiments are excluded.

It reads every `summary_*.json` / `predictions_*.npz` pair (smoke runs are
skipped) and writes:

- `results.csv`: exact match with 95% Wilson interval, free-cell accuracy,
  validity, NFE and time per puzzle for each evaluation.
- `seeds.csv`: mean, std, min and max over training seeds per variant.
- `by_rating.csv`: exact match per rating band and run, with n and CI.
  `by_rating.png` shows the mean across runs and individual runs as dots;
  it does not pool repeated test puzzles across seeds for confidence intervals.
- `source_by_rating.csv`: sources compared only within one rating band, for
  cells with at least 30 puzzles.
- `paired.csv`: McNemar tests on the same puzzles (variants with the same
  seed; MS1 and the authors' checkpoint against everything).
- `costs.csv`: GPU hours per training stage from `timings.jsonl`.
- `inference_tradeoff.png`: exact match against NFE for tagged sweeps, with
  separate lines for different samplers.
- `examples_<variant>.png`: best, median and worst test puzzle, ranked by
  wrong cells, ties by rating (hardest first).

Evaluations whose checkpoint lies outside their run folder are labelled
`<method>_authors`; MS1 re-scores are labelled `ms1`.
- Selfcond is reported with Euler sampling at 4,096 NFE (`--tag euler4096`),
  which solves more puzzles than the held-t sampler; its default held-t
  evaluation appears as tag `heldt4096`.
