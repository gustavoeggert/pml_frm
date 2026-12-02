"""
Tables and figures for the MS2 report, built from the run folders in MS2/runs.

Every predictions_<name>.npz / summary_<name>.json pair counts as one evaluation.
All evaluations of a dataset use the same seeded random test sample, so they
can be compared puzzle by puzzle. Run from the repo root after copying the run
folders from Hydra:

    python -m MS2.analyze --runs-dir MS2/runs --out-dir MS2/figures

Outputs (missing runs are skipped):
    results.csv           one row per evaluation: accuracy with 95% CI, NFE, time
    seeds.csv             mean, std, min and max over training seeds per variant
    by_rating.csv         exact match per rating band, with n and 95% CI
    source_by_rating.csv  sources compared only inside the same rating band
    paired.csv            solved-by-one-but-not-the-other counts + McNemar test
    costs.csv             GPU time per training stage
    by_rating.png, inference_tradeoff.png, examples_<variant>.png
"""

import argparse
import json
from math import comb, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from MS1.metrics import RATING_EDGES, count_violations, rating_band

VARIANT_ORDER = ["ms1", "flow", "selfcond", "frm", "frm_authors"]
VARIANT_COLORS = {"ms1": "#7f7f7f", "flow": "#1f77b4", "selfcond": "#ff7f0e",
                  "frm": "#d62728", "frm_authors": "#2ca02c"}
BAND_ORDER = list(rating_band(np.array([0, *[e + 1 for e in RATING_EDGES]])))
MIN_CELL = 30  # smallest source x band cell that is reported
# The stage-A model solves more puzzles with Euler sampling than with the held-t
# sampler it is evaluated with by default, so its Euler evaluation is the main
# result: {variant: (tag of the main evaluation, new tag for the default one)}.
MAIN_TAG = {"selfcond": ("euler4096", "heldt4096")}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(centre - half, 0.0), min(centre + half, 1.0)


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _variant(summary, run_dir):
    """Variant name; checkpoints from outside the run folder are the authors' models."""
    method = summary.get("method", "frm")
    if method == "ms1":
        return "ms1"
    ckpt = Path(summary.get("checkpoint", ""))
    own = run_dir.name in ckpt.parts
    return method if own else f"{method}_authors"


def load_runs(runs_dir):
    """One dict per evaluation, with the per-puzzle arrays loaded."""
    runs = []
    for summary_path in sorted(Path(runs_dir).glob("*/summary_*.json")):
        name = summary_path.stem.removeprefix("summary_")
        npz = summary_path.with_name(f"predictions_{name}.npz")
        if not npz.is_file() or "smoke" in summary_path.parent.name:
            continue
        summary = json.loads(summary_path.read_text())
        arrays = dict(np.load(npz, allow_pickle=False))
        method = summary.get("method", name.split("_")[0])
        variant = _variant(summary, summary_path.parent)
        tag = name[len(method) + 1:] if name.startswith(method + "_") else ""
        if variant in MAIN_TAG:
            tag = {MAIN_TAG[variant][0]: "", "": MAIN_TAG[variant][1]}.get(tag, tag)
        runs.append({
            "run": summary_path.parent.name,
            "name": name,
            "tag": tag,
            "variant": variant,
            "dataset": summary.get("dataset", "sudoku"),
            "seed": summary.get("seed"),
            "summary": summary,
            **arrays,
        })
    return runs


def per_puzzle(run):
    """Solved flags and number of wrong free cells for every test puzzle."""
    pred, sol, clues = run["pred"], run["solution"], run["clues"]
    wrong = ((pred != sol) & ~clues).sum(axis=1)
    return wrong == 0, wrong


def results_table(runs):
    rows = []
    for r in runs:
        solved, wrong = per_puzzle(r)
        free = (~r["clues"]).sum()
        n, k = len(solved), int(solved.sum())
        lo, hi = wilson(k, n)
        s = r["summary"]
        row = {"dataset": r["dataset"], "variant": r["variant"], "tag": r["tag"], "seed": r["seed"],
               "run": r["run"], "n": n, "exact": k / n, "exact_lo": lo, "exact_hi": hi,
               "cell_acc_free": 1 - wrong.sum() / max(free, 1),
               "nfe": s.get("nfe_per_puzzle"), "ms_per_puzzle": s.get("ms_per_puzzle"),
               "device": s.get("device"), "checkpoint_step": s.get("checkpoint_step")}
        if r["dataset"] == "sudoku":
            row["valid"] = float((count_violations(r["pred"]) == 0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def seed_table(results):
    main = results[results["tag"] == ""]
    g = main.groupby(["dataset", "variant"])["exact"]
    return g.agg(n_seeds="count", mean="mean", std="std", min="min", max="max").reset_index()


def _bands(run):
    return rating_band(run["ratings"])


def by_rating(runs):
    rows = []
    for r in runs:
        if "ratings" not in r:
            continue
        solved, _ = per_puzzle(r)
        bands = _bands(r)
        for band in BAND_ORDER:
            m = bands == band
            n, k = int(m.sum()), int(solved[m].sum())
            lo, hi = wilson(k, n)
            rows.append({"variant": r["variant"], "tag": r["tag"], "seed": r["seed"], "run": r["run"],
                         "band": band, "n": n, "exact": k / n if n else np.nan, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def source_by_rating(runs, min_cell=MIN_CELL):
    """Sources are only compared inside one rating band, and only for cells with n >= min_cell."""
    rows = []
    for r in runs:
        if "sources" not in r or r["tag"]:
            continue
        solved, _ = per_puzzle(r)
        bands = _bands(r)
        for band in BAND_ORDER:
            for src in np.unique(r["sources"]):
                m = (bands == band) & (r["sources"] == src)
                n, k = int(m.sum()), int(solved[m].sum())
                if n < min_cell:
                    continue
                lo, hi = wilson(k, n)
                rows.append({"variant": r["variant"], "seed": r["seed"], "run": r["run"], "band": band,
                             "source": src, "n": n, "exact": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def _external(run):
    return run["variant"] == "ms1" or run["variant"].endswith("_authors")


def paired(runs):
    """McNemar comparison on the same test puzzles: variants with the same seed, external models with all."""
    main = [r for r in runs if not r["tag"]]
    rows = []
    for i, a in enumerate(main):
        for b in main[i + 1:]:
            if a["dataset"] != b["dataset"] or a["solution"].shape != b["solution"].shape:
                continue
            if not (_external(a) or _external(b) or (a["seed"] == b["seed"] and a["variant"] != b["variant"])):
                continue
            if not np.array_equal(a["solution"], b["solution"]):
                continue
            sa, _ = per_puzzle(a)
            sb, _ = per_puzzle(b)
            only_a, only_b = int((sa & ~sb).sum()), int((~sa & sb).sum())
            rows.append({"dataset": a["dataset"], "a": a["run"] + ":" + a["name"],
                         "b": b["run"] + ":" + b["name"],
                         "a_only": only_a, "b_only": only_b, "both": int((sa & sb).sum()),
                         "neither": int((~sa & ~sb).sum()), "p_mcnemar": mcnemar_p(only_a, only_b)})
    return pd.DataFrame(rows)


def costs(runs_dir):
    rows = []
    for path in sorted(Path(runs_dir).glob("*/timings.jsonl")):
        if "smoke" in path.parent.name:
            continue
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for stage in sorted({r["stage"] for r in recs}):
            rs = [r for r in recs if r["stage"] == stage]
            rows.append({"run": path.parent.name, "stage": stage, "segments": len(rs),
                         "steps": max(r["end_step"] for r in rs) - min(r["start_step"] for r in rs),
                         "gpu_hours": sum(r["seconds"] for r in rs) / 3600,
                         "gpus": ", ".join(sorted({r["gpu"] for r in rs}))})
    return pd.DataFrame(rows)


def _ordered(variants):
    return sorted(variants, key=lambda v: VARIANT_ORDER.index(v) if v in VARIANT_ORDER else len(VARIANT_ORDER))


def plot_by_rating(table, out):
    """Pooled exact match per band; dots are single seeds, bars the pooled 95% Wilson CI."""
    main = table[table["tag"] == ""]
    if main.empty:
        return
    variants = _ordered(main["variant"].unique())
    width = 0.8 / len(variants)
    x = np.arange(len(BAND_ORDER))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, v in enumerate(variants):
        d = main[main["variant"] == v]
        pos = x + (i - (len(variants) - 1) / 2) * width
        for j, band in enumerate(BAND_ORDER):
            b = d[d["band"] == band]
            n, k = b["n"].sum(), (b["exact"] * b["n"]).sum()
            if n == 0:
                continue
            lo, hi = wilson(round(k), n)
            ax.bar(pos[j], k / n, width, color=VARIANT_COLORS.get(v), label=v if j == 0 else None)
            yerr = np.clip([[k / n - lo], [hi - k / n]], 0, None)
            ax.errorbar(pos[j], k / n, yerr=yerr, color="black", capsize=2, lw=1)
            ax.scatter(np.full(len(b), pos[j]), b["exact"], color="black", s=8, zorder=3)
    first = main[main["run"] == main["run"].iloc[0]]
    ns = dict(zip(first["band"], first["n"]))
    ax.set_xticks(x)
    ax.set_xticklabels([f"rating {b}\n(n={ns.get(b, 0)})" for b in BAND_ORDER])
    ax.set_ylabel("exact match (solved puzzles)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=len(variants), loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_tradeoff(results, out):
    """Exact match against function evaluations for checkpoints evaluated at several settings."""
    groups = [g for _, g in results.groupby(["run", "variant"]) if g["nfe"].nunique() > 1]
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for g in groups:
        g = g.sort_values("nfe")
        v = g["variant"].iloc[0]
        yerr = np.clip([g["exact"] - g["exact_lo"], g["exact_hi"] - g["exact"]], 0, None)
        ax.errorbar(g["nfe"], g["exact"], yerr=yerr,
                    marker="o", capsize=2, color=VARIANT_COLORS.get(v), label=f"{v} ({g['run'].iloc[0]})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("function evaluations per puzzle")
    ax.set_ylabel("exact match")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def pick_examples(run):
    """Best, median and worst test puzzle of one evaluation.

    Puzzles are ranked by wrong free cells, ties by rating from hard to easy:
    the best case is the hardest solved puzzle, the worst the failure with the
    most wrong cells, and among those the easiest one.
    """
    _, wrong = per_puzzle(run)
    rating = run.get("ratings", np.zeros(len(wrong)))
    order = np.lexsort((-rating, wrong))
    return {"best": int(order[0]), "median": int(order[len(order) // 2]), "worst": int(order[-1])}


def plot_examples(run, out):
    from MS1.visualization import show

    picks = pick_examples(run)
    _, wrong = per_puzzle(run)
    idx = list(picks.values())
    clue_boards = [np.where(run["clues"][i], run["solution"][i], 0) for i in idx]
    titles = []
    for label, i in picks.items():
        extra = f", rating {int(run['ratings'][i])}" if "ratings" in run else ""
        result = "solved" if wrong[i] == 0 else f"{wrong[i]} wrong cells"
        titles.append(f"{label}: puzzle {i}{extra}\n{result}")
    fig = show([run["pred"][i] for i in idx], clues=clue_boards, target=[run["solution"][i] for i in idx],
               titles=titles, show_plot=False)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return picks


def main():
    p = argparse.ArgumentParser(description="Build MS2 report tables and figures.")
    p.add_argument("--runs-dir", default="MS2/runs")
    p.add_argument("--out-dir", default="MS2/figures")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"No evaluations found in {args.runs_dir}")

    results = results_table(runs)
    tables = {"results": results, "seeds": seed_table(results), "by_rating": by_rating(runs),
              "source_by_rating": source_by_rating(runs), "paired": paired(runs), "costs": costs(args.runs_dir)}
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name in ("results", "seeds", "paired", "costs"):
            print(f"\n== {name}\n{tables[name].to_string(index=False, float_format=lambda v: f'{v:.4f}')}")

    plot_by_rating(tables["by_rating"], out / "by_rating.png")
    plot_tradeoff(results, out / "inference_tradeoff.png")
    for variant in results["variant"].unique():
        cands = [r for r in runs if r["variant"] == variant and not r["tag"] and r["dataset"] == "sudoku"]
        if cands:
            run = min(cands, key=lambda r: (r["seed"] is None, r["seed"] or 0, r["run"]))
            picks = plot_examples(run, out / f"examples_{variant}.png")
            print(f"examples_{variant}.png from {run['run']}: {picks}")


if __name__ == "__main__":
    main()
