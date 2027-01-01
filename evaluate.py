"""Compare preselected bids on the published test set. Run from the repository root."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from policy import BIDS, CAPS, Log, fit
from prepare import CUTS, DATA, N_CELLS, SHAPE, identifiers

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = range(31001, 31011)


def load(split):
    with np.load(DATA / f"{split}.npz") as file:
        return Log(**file)


def coordinates(bins):
    """Map each fine cell to its enclosing training quantile blocks."""
    grid = np.unravel_index(np.arange(N_CELLS), SHAPE)
    return np.stack(
        [
            np.searchsorted(CUTS[str(bins)][j], np.r_[CUTS["16"][j], np.inf][idx])
            for j, idx in enumerate(grid)
        ]
    )


def random_blocks(bins, seed, n_folds=4):
    shape = tuple(len(c) + 1 for c in CUTS[str(bins)])
    cells = np.ravel_multi_index(coordinates(bins), shape)
    assignment = np.random.default_rng(seed).integers(
        n_folds, size=np.prod(shape), dtype=np.int32
    )
    return assignment[cells]


def designs():
    """One axis holds out quartiles, two hold out quadrants, three hold out
    groups with the same number of above-median coordinates."""

    for bins in (8, 4):
        for seed in SEEDS:
            yield f"grid{bins}", str(seed), random_blocks(bins, seed)
    quartiles = coordinates(4)
    upper = quartiles // 2
    for i in range(5):
        yield "axis", f"f{i}", quartiles[i]
    for i, j in combinations(range(5), 2):
        yield "pair", f"f{i}+f{j}", 2 * upper[i] + upper[j]
    for i, j, k in combinations(range(5), 3):
        yield "triple", f"f{i}+f{j}+f{k}", upper[i] + upper[j] + upper[k]
    for seed in (4811, 233, 317, 569, 881, 901):
        yield "grid16", str(seed), random_blocks(16, seed)


def fit_excluding(train, folds, held):
    return fit(train.subset(folds[train.cell] != held), folds)


def blocked_scores(train, validation, test, folds):
    totals = np.zeros((2, 2, len(CAPS), 2))
    for held in range(4):
        model = fit_excluding(train, folds, held)
        for j, log in enumerate((validation, test)):
            part = log.subset(folds[log.cell] == held)
            totals[j] += model.score(part)
    return totals


def at_reference(spend):
    """Find adjacent policies bracketing reference spend. Value is never an input."""
    crossings = np.flatnonzero((spend[:-1] <= 1) & (spend[1:] >= 1))
    if not len(crossings):
        return None
    left = crossings[np.argmin(abs(CAPS[crossings] - 1))]
    return left, (1 - spend[left]) / max(spend[left + 1] - spend[left], 1e-14)


def mix(menu, bracket):
    if bracket is None:
        return np.full(menu.shape[1:], np.nan)
    left, p = bracket
    return (1 - p) * menu[left] + p * menu[left + 1]


def metrics(protocol, key, method, val, test):
    # Only the spend column of the validation menu selects a deployable mixture.
    fixed = test[CAPS == 1][0]
    reserve = test[CAPS == 0.98][0]
    calibrated = mix(test, at_reference(val[:, 0]))
    # Retrospective comparison, never used to choose the reported fixed policies.
    matched = mix(test, at_reference(test[:, 0]))
    deltas = 100 * (np.r_[fixed, reserve, calibrated, matched[1]] - 1)
    return [
        protocol,
        key,
        method,
        *[f"{x:.8f}" if np.isfinite(x) else "" for x in deltas],
    ]


def run():
    train, val, test = map(load, ("train", "validation", "test"))
    # Diagnostic only. Calibration excludes blocks but full refit permits same-cell history.
    model = fit(train, random_blocks(8, 31001, 3))
    base_val = model.score(val) / val.reference
    base_test = model.score(test) / test.reference
    yield metrics("official", "all", "four_leaf", base_val[0], base_test[0])
    yield metrics("official", "all", "unblocked_diagnostic", base_val[1], base_test[1])
    del model
    for protocol, key, folds in designs():
        val_scores, test_scores = blocked_scores(train, val, test, folds)
        for i, method in enumerate(("four_leaf", "local")):
            yield metrics(
                protocol,
                key,
                method,
                val_scores[i] / val.reference,
                test_scores[i] / test.reference,
            )
        print(protocol, key, flush=True)


def generate():
    RESULTS.mkdir(exist_ok=True)
    temporary = RESULTS / "runs.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "key",
                "method",
                "spend_100",
                "value_100",
                "spend_98",
                "value_98",
                "spend_val",
                "value_val",
                "value_at_equal_spend",
            ]
        )
        for row in run():
            writer.writerow(row)
            stream.flush()
    temporary.replace(RESULTS / "runs.csv")


def summarize():
    """Print paired results from the CSV, without running model estimation."""
    with (RESULTS / "runs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["split"], r["key"], r["method"]): r for r in rows}
    anchor = index["official", "all", "four_leaf"]
    print("Four-leaf reference on the published split")
    print(
        f"  value {float(anchor['value_100']):+.3f}%   spend {float(anchor['spend_100']):+.3f}%"
    )
    print("Local columns use a 98% training cap. Gap and wins use equal test spend.")
    print("                           Local changes       Matched-spend comparison")
    print("Split       Runs      Value       Spend        Gap (pp)      Wins")
    for design in ("grid8", "grid4", "axis", "pair", "triple", "grid16"):
        selected = [r for r in rows if r["split"] == design and r["method"] == "local"]
        gaps = [
            float(r["value_at_equal_spend"])
            - float(index[design, r["key"], "four_leaf"]["value_at_equal_spend"])
            for r in selected
        ]
        value = mean(float(r["value_98"]) for r in selected)
        spend = mean(float(r["spend_98"]) for r in selected)
        print(
            f"{design:<10}{len(selected):>5}{value:>10.3f}%{spend:>11.3f}%{mean(gaps):>15.3f}{sum(g > 0 for g in gaps):>10}"
        )


def example(path):
    """Trace the first test impression without using its outcome to choose a bid."""
    with path.open(newline="") as stream:
        row = next(csv.DictReader(stream))
    features = [np.array([float(row[f"f{i}"])]) for i in range(5)]
    cells, leaves = identifiers(features)
    cell, leaf = cells[0], leaves[0]
    train = load("train")
    cap = np.flatnonzero(CAPS == 0.98)[0]
    seed = SEEDS.start
    print(f"First test impression, logged bid {row['policy']}x, seed {seed}")
    for bins in (8, 4):
        positions = coordinates(bins)
        same = np.all(positions == positions[:, [cell]], axis=0)
        excluded = train.totals[same[train.cell], :, 0].sum()
        folds = random_blocks(bins, seed)
        model = fit_excluding(train, folds, folds[cell])
        group = 4 * model.suggestion[cell] + leaf
        weight = model.weight[cell]
        probabilities = (
            weight * model.refined[cap, group]
            + (1 - weight) * model.fallback[cap, leaf]
        )
        print(
            f"grid{bins}  ranges {(positions[:, cell] + 1).tolist()}"
            f"  same block {excluded:,.0f} training rows"
            f"  mean multiplier {probabilities @ BIDS:.2f}x"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--summary", action="store_true", help="Read the saved results only"
    )
    mode.add_argument(
        "--example",
        type=Path,
        nargs="?",
        const=DATA / "test.csv",
        help="Trace the first test impression after running prepare.py",
    )
    args = parser.parse_args()
    if args.example:
        example(args.example)
    else:
        if not args.summary:
            generate()
        summarize()
