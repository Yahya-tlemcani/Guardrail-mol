"""Compact reproducible extension experiments for the defense."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from guardrail_mol.data import split, smoke_smiles
from guardrail_mol.data.cache import cached_clean
from guardrail_mol.extended import continual, dataset, efficiency
from guardrail_mol.utils import seed_all
from guardrail_mol.privacy_agent import federated, security_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("experiments/defense"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.fast:
        raw = smoke_smiles()
        sizes = dict(P_judge_train=25, P_val=13, P_cal=13, P_test=13, P_gen=20)
    else:
        with Path("data/zinc250k.csv").open(encoding="utf-8") as handle:
            raw = [r["smiles"] for r in csv.DictReader(handle)]
        indices = np.random.default_rng(2026).choice(len(raw), 1200, replace=False)
        raw = [raw[i] for i in indices]
        sizes = dict(P_judge_train=200, P_val=100, P_cal=90, P_test=120, P_gen=100)
    digest = hashlib.sha256("\n".join(raw).encode()).hexdigest()
    records, _, _ = cached_clean(raw, digest, Path("data/preprocessed"))
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "seeds": [11, 22, 33],
        "corpus_sha256": digest,
        "fast": args.fast,
        "raw_count": len(raw),
        "label_efficiency": [],
        "compression": [],
        "continual": [],
        "ssl_loss": [],
    }
    result["federated"] = []
    result["security"] = security_demo()
    for seed in result["seeds"]:
        seed_all(seed)
        pools = split(records, sizes, seed)
        train, val, test, unlabeled = [
            dataset(pools[k]) for k in ("P_judge_train", "P_cal", "P_test", "P_unlab")
        ]
        epochs = 2 if args.fast else 6
        rows, compression, loss = efficiency(train, val, test, unlabeled, seed, epochs)
        result["label_efficiency"].extend(rows)
        result["compression"].extend(compression)
        result["ssl_loss"].append(dict(seed=seed, loss=loss))
        result["continual"].extend(continual(train, test, seed, epochs))
        result["federated"].extend(
            federated(
                train,
                test,
                [r.scaffold for r in pools["P_judge_train"]],
                seed,
                2 if args.fast else 8,
            )
        )
        (args.output / "extensions.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Completed seed {seed}", flush=True)


if __name__ == "__main__":
    main()
