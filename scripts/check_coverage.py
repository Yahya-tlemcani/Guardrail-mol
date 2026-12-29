"""Compare initial and updated intervals on the same final R3 samples."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("experiments/zinc_pilot"))
    args = parser.parse_args()
    config = json.loads((args.run / "run.json").read_text(encoding="utf-8"))["config"]
    samples = pd.read_csv(args.run / "samples.csv")
    rows = samples.loc[
        (samples.regime == "R3") & (samples.step == config["rl_steps"])
    ].dropna(subset=["judge", "oracle", "width", "original_width", "similarity"])
    if rows.empty:
        parser.error("No valid final R3 samples in this run.")
    error = (rows.judge - rows.oracle).abs()
    for name in ("original_width", "width"):
        covered = error <= rows[name] / 2
        by_seed = covered.groupby(rows.seed).mean()
        print(f"{name}: coverage {by_seed.mean():.2%}, median width {rows[name].median():.3f}")
    narrow = rows.width <= config["width"]
    similar = rows.similarity >= config["similarity"]
    print(f"Valid samples: {len(rows)}")
    print(f"Width criterion: {narrow.sum()}, similarity criterion: {similar.sum()}")
    print(f"Accepted: {(narrow & similar).sum()}")


if __name__ == "__main__":
    main()
