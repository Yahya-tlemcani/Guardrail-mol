"""Demonstrate the saved pilot Transformer, judge, oracle and abstention policy."""

import argparse
import csv
import hashlib
import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Draw

from guardrail_mol.data import split
from guardrail_mol.data.cache import cached_clean
from guardrail_mol.generator import LanguageModel, Vocabulary, sample
from guardrail_mol.judge import Ensemble, Judge
from guardrail_mol.judge.conformal import calibrate, radius
from guardrail_mol.judge.ood import fingerprints, max_similarity
from guardrail_mol.oracle import Oracle
from guardrail_mol.utils import seed_all


def export_demo(path, cases, config):
    """Embed the computed examples and RDKit drawings in a self-contained page."""
    for case in cases:
        image = Draw.MolToImage(Chem.MolFromSmiles(case["smiles"]), size=(720, 420))
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        case["image"] = b64encode(buffer.getvalue()).decode("ascii")
    data = {"cases": cases, "width": config["width"], "similarity": config["similarity"]}
    template = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    path.write_text(template.replace("__PILOT_DATA__", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("experiments/zinc_pilot"))
    parser.add_argument("--smiles", default="CCCCCCCCCCCCCCCC")
    parser.add_argument("--html", type=Path, help="Export the computed cases for offline viewing")
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed_all(11)
    metadata = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    with Path("data/zinc250k.csv").open(encoding="utf-8") as handle:
        raw = [r["smiles"] for r in csv.DictReader(handle)]
    indices = np.random.default_rng(2026).choice(len(raw), metadata["data_limit"], replace=False)
    raw = [raw[i] for i in indices]
    digest = hashlib.sha256("\n".join(raw).encode()).hexdigest()
    assert digest == metadata["data_sha256"], "Pilot corpus mismatch"
    records, _, _ = cached_clean(raw, digest, Path("data/preprocessed"))
    pools = split(records, config["pools"], 11)
    state = torch.load(args.run / "judge_11.pt", map_location="cpu", weights_only=True)
    members = []
    for weights in state["weights"]:
        model = Judge("GINE", config["judge_width"], config["judge_depth"])
        model.load_state_dict(weights)
        members.append(model.eval())
    judge = Ensemble(members, state["center"], state["scale"], "cpu")
    cal = pools["P_cal"]
    cm, cs = judge.predict([r.smiles for r in cal])
    q = calibrate(np.array([r.labels["qed"] for r in cal]), cm, cs, config["alpha"])
    generator = torch.load(args.run / "transformer_11.pt", map_location="cpu", weights_only=True)
    vocab = Vocabulary([r.selfies for r in pools["P_gen"]])
    assert generator["vocabulary"] == vocab.tokens
    lm = LanguageModel(len(vocab.tokens), config, "Transformer")
    lm.load_state_dict(generator["weights"])
    lm.eval()
    ids = sample(lm, 8, config["max_length"], "cpu")
    smiles = [vocab.decode(row[1:].tolist()) for row in ids]
    smiles = [s for s in smiles if s][:3]
    labels = [f"Transformer {i + 1}" for i in range(len(smiles))]
    smiles.append(args.smiles)
    labels.append("Contrôle")
    if args.html:
        # Include a separate, clearly identified test example for comparison.
        test = [r.smiles for r in pools["P_test"]]
        smiles.extend(test)
        labels.extend(["Test"] * len(test))
    mean, std = judge.predict(smiles)
    fp = fingerprints([r.smiles for r in pools["P_judge_train"]])
    oracle = Oracle()
    print("Molécule | Juge | Oracle | Intervalle | Décision")
    cases = []
    for label, s, m, u in zip(labels, smiles, mean, std):
        if not np.isfinite(m):
            print(s, "| invalide | abstention")
            continue
        r = float(radius(u, q))
        similarity = float(max_similarity([s], fp)[0])
        accept = 2 * r <= config["width"] and similarity >= config["similarity"]
        if label == "Test" and not accept:
            continue
        truth = oracle(s, "qed")
        if truth is None:
            print(s, "| invalide | abstention")
            continue
        print(
            f"{s} | {m:.3f} | {truth:.3f} | [{m - r:.3f}, {m + r:.3f}] | {'acceptation' if accept else 'abstention'} (sim={similarity:.2f})"
        )
        if args.html:
            cases.append(
                {
                    "label": label,
                    "smiles": s,
                    "judge": float(m),
                    "oracle": truth,
                    "radius": r,
                    "similarity": similarity,
                    "accept": bool(accept),
                }
            )
        if label == "Test":
            break
    if args.html:
        if not cases:
            parser.error("Aucune molécule valide pour la démonstration.")
        export_demo(args.html, cases, config)
        print(f"Démonstration hors ligne : {args.html.resolve()}")


if __name__ == "__main__":
    main()
