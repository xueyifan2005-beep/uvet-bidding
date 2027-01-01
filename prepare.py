"""Stream the two Criteo files into sufficient statistics. No identifiers enter the model."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
# Adjacent training quantiles that coincide were collapsed. The tree thresholds
# are a reconstruction from the training split, shared by all policies.
CUTS = json.loads((ROOT / "cuts.json").read_text())
SHAPE = tuple(len(c) + 1 for c in CUTS["16"])
N_CELLS = int(np.prod(SHAPE))
BASE = "https://huggingface.co/datasets/criteo/uvet-benchmark/resolve/d2701b0d23e1d30942c44e24bed0d88fbde23281/"
DIGESTS = {
    "train": "c5871e9c6e97fb4aea17777979380420ab25947de0051f8338b37d1b240524fc",
    "test": "d5c4a02965e0d191e0423f73c1735cb3a636a146c155cfcecabd6c9ab8592e4d",
}
ROWS = {"train": 43354280, "validation": 21677140, "test": 21677141}


def fetch(folder, split):
    path = folder / f"{split}.csv"
    source = path if path.exists() else path.with_suffix(".part")
    if source != path:
        url = BASE + f"uvet_benchmark_{split}.csv"
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", "-o", str(source), url], check=True
        )
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[split]:
            raise ValueError(f"Unexpected SHA-256 for {source}")
    if source != path:
        source.rename(path)
    return path


def batches(path, *, validation=False):
    with path.open("rb") as stream:
        names = stream.readline().decode().strip().split(",")
        names[0] = "row"
        while chunk := stream.read(64 * 1024**2):
            # The public files contain only numeric fields and one record per line.
            frame = pl.read_csv(
                io.BytesIO(chunk + stream.readline()),
                has_header=False,
                new_columns=names,
                schema_overrides=[pl.Float64] * len(names),
                infer_schema=False,
                n_threads=4,
            )
            if "is_val" in names:
                frame = frame.filter(pl.col("is_val") == int(validation))
            yield frame


def identifiers(features):
    """The frozen cuts use standardized feature units, with thresholds between observed values."""
    cell = np.zeros(len(features[0]), dtype=np.int32)
    for values, cuts in zip(features, CUTS["16"], strict=True):
        cell *= len(cuts) + 1
        cell += np.searchsorted(cuts, values).astype(np.int32)
    tree = CUTS["tree"]
    left = features[3] <= tree["f3"]
    leaf = np.where(left, features[1] > tree["f1"], 2 + (features[4] > tree["f4"]))
    return cell, leaf


def aggregate(path, split):
    # Last axis contains won impressions, total spend, total value in that order.
    totals = np.zeros((N_CELLS * 4 * 5, 3))
    for frame in batches(path, validation=split == "validation"):
        x = [frame[f"f{i}"].to_numpy() for i in range(5)]
        cell, leaf = identifiers(x)
        arm = np.rint(frame["policy"].to_numpy() * 10).astype(np.int32) - 8
        if not np.all((arm >= 0) & (arm <= 4)):
            raise ValueError("Unknown bid multiplier")
        key = (cell * 4 + leaf) * 5 + arm
        np.add.at(totals[:, 0], key, 1)
        for col, name in enumerate(("spend", "value"), 1):
            np.add.at(totals[:, col], key, frame[name].to_numpy())
    if totals[:, 0].sum() != ROWS[split] or not np.isfinite(totals).all():
        raise ValueError(f"Invalid split: {split}")
    totals = totals.reshape(-1, 5, 3)
    used = np.flatnonzero(totals[:, :, 0].sum(1))
    np.savez(DATA / f"{split}.npz", cell=used // 4, leaf=used % 4, totals=totals[used])
    print(
        split,
        int(totals[:, :, 0].sum()),
        len(used),
        "occupied cell/leaf pairs",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=DATA)
    folder = parser.parse_args().raw
    DATA.mkdir(exist_ok=True)
    folder.mkdir(exist_ok=True, parents=True)
    for split in DIGESTS:
        path = fetch(folder, split)
        aggregate(path, split)
        if split == "train":
            aggregate(path, "validation")
