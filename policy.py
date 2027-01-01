"""A reference four-leaf allocation and a local refinement of the same leaves."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from prepare import N_CELLS, SHAPE

BIDS = np.arange(8, 13) / 10
CAPS = np.round(np.arange(0.85, 1.141, 0.005), 4)
MIN_WINS = 150
# A fixed trade-off on normalized changes, close to the global elasticity ratio.
COST_WEIGHT = 0.14


@dataclass
class Log:
    """One record per occupied (grid cell, leaf), with five arms per record."""

    cell: np.ndarray
    leaf: np.ndarray
    totals: np.ndarray

    def subset(self, mask):
        return Log(self.cell[mask], self.leaf[mask], self.totals[mask])

    @property
    def reference(self):
        return self.totals[:, 2, 1:].sum(0)


def group_totals(values, labels, n):
    """Sum by group while preserving the five randomized arms."""
    cols = values.reshape(len(labels), 15).T
    return np.stack(
        [np.bincount(labels, weights=col, minlength=n) for col in cols], 1
    ).reshape(n, 5, 3)


def power_curve(totals):
    """Fit a separate power law to each leaf's spend and value totals."""
    y = totals[:, :, 1:]
    x = np.log(BIDS)
    slope = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    exponent = np.einsum("iak,a->ik", np.log(np.maximum(y, 1e-20)), slope)
    curve = np.exp(x[None, :, None] * np.clip(exponent[:, None, :], -3, 3))
    return curve * (y.sum(1, keepdims=True) / curve.sum(1, keepdims=True))


def frontier(points):
    """Return arm indices along the upper concave cost/value frontier."""
    path = []
    for arm in np.lexsort((-points[:, 1], points[:, 0])):
        cost, value = points[arm]
        if path and (value <= points[path[-1], 1] or cost == points[path[-1], 0]):
            continue
        while len(path) > 1:
            a, b = points[path[-2:]]
            if (b[1] - a[1]) * (cost - b[0]) > (value - b[1]) * (b[0] - a[0]):
                break
            path.pop()
        path.append(arm)
    return path


def allocate(totals, *, smooth=False):
    """Solve the fractional LP for each training budget by sorting marginal slopes."""
    active = totals[:, :, 0].min(1) >= MIN_WINS
    curves = power_curve(totals) if smooth else totals[:, :, 1:].copy()
    curves[~active] = totals[~active, 2:3, 1:]
    policy = np.zeros((len(CAPS), len(curves), 5))
    edges = []
    spent = 0.0
    for group, points in enumerate(curves):
        path = frontier(points)
        spent += points[path[0], 0]
        policy[:, group, path[0]] = 1.0
        for start, end in zip(path, path[1:]):
            cost, value = points[end] - points[start]
            edges.append((value / cost, cost, group, start, end))
    budget = CAPS * curves[:, 2, 0].sum()
    for _, cost, group, start, end in sorted(edges, reverse=True):
        share = np.clip((budget - spent) / cost, 0, 1)
        policy[:, group, start] -= share
        policy[:, group, end] += share
        spent += cost
    policy[:, ~active] = np.eye(5)[2]
    return policy


def coverage(occupied):
    """Number of axes with an occupied one-step neighbor on either side."""
    a = occupied.reshape(SHAPE)
    count = np.zeros(SHAPE, dtype=np.uint8)
    for axis in range(5):
        lines = a.swapaxes(axis, 0)
        adjacent = np.zeros_like(lines)
        adjacent[1:] |= lines[:-1]
        adjacent[:-1] |= lines[1:]
        count += adjacent.swapaxes(0, axis)
    return count.ravel()


def kernel(totals):
    grid = totals.astype(np.float32).reshape(*SHAPE, 5, 3)
    return gaussian_filter(
        grid, (0.58, 0.58, 0.464, 0.58, 0.58, 0, 0), mode="constant", truncate=2.5
    ).reshape(-1, 5, 3)


def suggested_arm(local):
    def relative(values):
        return values / np.maximum(values.mean(1, keepdims=True), 1e-15) - 1

    gain = relative(local[:, :, 2]) - COST_WEIGHT * relative(local[:, :, 1])
    return gain.argmax(1)


@dataclass
class Policy:
    baseline: np.ndarray
    fallback: np.ndarray
    refined: np.ndarray
    suggestion: np.ndarray
    weight: np.ndarray

    def groups(self, log):
        return 4 * self.suggestion[log.cell] + log.leaf

    def score(self, log):
        """Spend and value at each cap. Arm totals already reflect the logged traffic scaling."""

        def apply(weights, group, mass=1.0):
            totals = group_totals(
                log.totals * np.broadcast_to(mass, len(group))[:, None, None],
                group,
                weights.shape[1],
            )
            return np.einsum("bga,gad->bd", weights, totals[:, :, 1:])

        weight = self.weight[log.cell]
        return np.stack(
            [
                apply(self.baseline, log.leaf),
                apply(self.fallback, log.leaf, 1 - weight)
                + apply(self.refined, self.groups(log), weight),
            ]
        )


def fit(train, folds):
    """Calibrate suggestions out of fold. Only training records are accepted here."""
    used = np.unique(folds[train.cell])
    if len(used) < 2:
        raise ValueError("Calibration needs at least two populated folds")
    totals = group_totals(train.totals, train.cell, N_CELLS)
    surfaces = {
        k: kernel(np.where((folds == k)[:, None, None], totals, 0.0)) for k in used
    }
    calibrated = np.zeros((20, 5, 3))
    for held in used:
        rows = train.subset(folds[train.cell] == held)
        # Every calibration row is scored without its own fold.
        local = sum(surfaces[k][rows.cell] for k in used if k != held)
        group = 4 * suggested_arm(local) + rows.leaf
        calibrated += group_totals(rows.totals, group, 20)
    leaves = calibrated.reshape(5, 4, 5, 3).sum(0)
    support = coverage(totals[:, :, 0].sum(1) > 0)
    return Policy(
        allocate(leaves),
        allocate(leaves, smooth=True),
        allocate(calibrated),
        suggested_arm(sum(surfaces.values())),
        np.minimum(0.5 * support, 1.0),
    )
