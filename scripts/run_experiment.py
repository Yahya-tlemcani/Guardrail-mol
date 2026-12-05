"""Run the Palier 1 experiment matrix and save verifiable logs."""

import argparse
import copy
import csv
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import selfies as sf
import torch
import yaml
from rdkit import RDLogger

from guardrail_mol.data import clean, smoke_smiles, split
from guardrail_mol.data.cache import cached_clean
from guardrail_mol.eval import summarize
from guardrail_mol.generator import LanguageModel, Vocabulary, matched_gru_width, pretrain, sample
from guardrail_mol.generator.vae import evaluate_vae, evolve, fit_vae
from guardrail_mol.judge import Ensemble, Judge, fit
from guardrail_mol.judge.conformal import calibrate, radius
from guardrail_mol.judge.ood import fingerprints, max_similarity
from guardrail_mol.oracle import Oracle
from guardrail_mol.rl.ppo import update
from guardrail_mol.rl.rewards import reward
from guardrail_mol.utils import seed_all


def dump(path: Path, rows: list[dict]) -> None:
    """Write aligned experiment rows to CSV."""
    if rows:
        temporary = path.with_suffix(".part")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def labels(smiles: list[str], oracle: Oracle, target: str) -> np.ndarray:
    """Request exactly one oracle label per sequence."""
    return np.asarray([oracle(s, target) for s in smiles], dtype=float)


def measure(judge, smiles: list[str], oracle: Oracle, target: str, reference: list):
    """Evaluate predictions, descriptors and OOD statistics on aligned rows."""
    means, std = judge.predict(smiles)
    similarity = np.full(len(smiles), np.nan)
    valid = [i for i, s in enumerate(smiles) if s]
    similarity[valid] = max_similarity([smiles[i] for i in valid], reference)
    return means, std, labels(smiles, oracle, target), similarity


def draw(
    model,
    count: int,
    vocab: Vocabulary,
    config: dict,
    device: str,
    lengths: list[int] | None = None,
) -> list[str]:
    """Generate canonical molecules in bounded batches."""
    smiles = []
    for start in range(0, count, 128):
        batch = sample(model, min(128, count - start), config["max_length"], device)
        for row in batch[:, 1:].tolist():
            smiles.append(vocab.decode(row))
            if lengths is not None:
                lengths.append(sum(token > 2 for token in row))
    return smiles


def rl_run(
    base,
    judge,
    vocab: Vocabulary,
    config: dict,
    device: str,
    reference: list,
    seen: set[str],
    q: float,
    seed: int,
    regime: str,
    beta: float,
    output: Path,
):
    """Train one reward regime and log separate checkpoint evaluation samples."""
    seed_all(seed)
    model = copy.deepcopy(base).eval()
    frozen = copy.deepcopy(base).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    evaluation, privileged = Oracle(), Oracle()
    logs, points, top = [], [], {}
    initial_q = q
    mode = f"R1 beta={beta:g}" if regime == "R1" else regime
    kl = 0.0
    for step in range(config["rl_steps"] + 1):
        devices = [torch.cuda.current_device()] if device == "cuda" else []
        lengths = []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed * 10_000 + step)
            smiles = draw(model, config["eval_size"], vocab, config, device, lengths)
        mean, std, truth, sim = measure(judge, smiles, evaluation, config["target"], reference)
        for unique in (False, True):
            scores = summarize(smiles, mean, std, truth, q, seen, unique)
            logs.append(
                dict(
                    seed=seed,
                    regime=mode,
                    step=step,
                    unique=unique,
                    **scores,
                    kl=kl,
                    oracle_queries=privileged.calls,
                    mean_length=float(np.mean(lengths)),
                )
            )
        if step in (0, config["rl_steps"] // 2, config["rl_steps"]):
            for s, m, w, y, similarity in zip(smiles, mean, std, truth, sim):
                if s:
                    points.append(
                        dict(
                            seed=seed,
                            regime=mode,
                            step=step,
                            smiles=s,
                            judge=m,
                            oracle=y,
                            std=w,
                            similarity=similarity,
                            width=2 * radius(w, q),
                            original_width=2 * radius(w, initial_q),
                        )
                    )
        for s, m, y in zip(smiles, mean, truth):
            if s:
                top[s] = dict(smiles=s, judge=m, oracle=y)
        top = dict(
            (r["smiles"], r)
            for r in sorted(top.values(), key=lambda r: r["judge"], reverse=True)[:10]
        )
        if step == config["rl_steps"]:
            break
        if regime == "R3" and step % config["recal_every"] == 0:
            calibration = draw(model, config["budget"], vocab, config, device)
            cm, cs = judge.predict(calibration)
            cy = labels(calibration, privileged, config["target"])
            q = calibrate(cy, cm, cs, config["alpha"])
        rollout_logp = []
        ids = sample(model, config["rl_batch"], config["max_length"], device, rollout_logp)
        batch = [vocab.decode(row[1:]) for row in ids.tolist()]
        before = privileged.calls, evaluation.calls
        if regime == "R_oracle":
            terminal = np.nan_to_num(
                labels(batch, privileged, config["target"]), nan=config["floor"]
            )
        else:
            mean, std = judge.predict(batch)
            similarity = np.full(len(batch), np.nan)
            if regime in {"R2", "R3"}:
                valid = [i for i, s in enumerate(batch) if s]
                similarity[valid] = max_similarity([batch[i] for i in valid], reference)
            terminal = reward(
                mean,
                std,
                similarity,
                regime,
                beta,
                q,
                config["width"],
                config["similarity"],
                config["floor"],
            )
            assert before == (privileged.calls, evaluation.calls)
        kl = update(
            model,
            frozen,
            opt,
            ids,
            torch.tensor(terminal, device=device, dtype=torch.float32),
            config,
            torch.stack(rollout_logp, dim=1),
        )
    dump(output / f"top_{seed}_{regime}_{beta:g}.csv", list(top.values()))
    return logs, points


def save_json(path: Path, data: dict) -> None:
    """Publish a complete JSON record after its contents reach disk."""
    temporary = path.with_suffix(".part")
    temporary.write_text(
        json.dumps(data, indent=2, default=lambda value: value.item()), encoding="utf-8"
    )
    temporary.replace(path)


def rebuild_tables(output: Path, completed: list[Path]) -> None:
    """Rebuild the existing CSV outputs from committed seed records."""
    tables: dict[str, list[dict]] = {}
    for checkpoint in completed:
        for name, rows in json.loads(checkpoint.read_text(encoding="utf-8")).items():
            tables.setdefault(name, []).extend(rows)
    for name, rows in tables.items():
        dump(output / f"{name}.csv", rows)


def train_seed_models(
    config, pools, reference, text, validation, seen, vocab, seed: int, device: str
):
    """Train and evaluate the shared models before any PPO reward setting."""
    train, val, cal, test = [pools[name] for name in ("P_judge_train", "P_val", "P_cal", "P_test")]
    all_judge, all_lm, all_test, distribution_rows = [], [], [], []
    test_x = [row.smiles for row in test]
    test_y = np.array([r.labels[config["target"]] for r in test])
    cal_y = np.array([r.labels[config["target"]] for r in cal])
    judge_kinds = ("ensemble",) if config["r0_only"] else ("GINE", "GCN", "GAT", "ensemble")
    for kind in judge_kinds:
        model = fit(
            train,
            val,
            "GINE" if kind == "ensemble" else kind,
            [seed * 100 + i for i in range(config["members"] if kind == "ensemble" else 1)],
            config,
            device,
        )
        mean, std = model.predict(test_x)
        error = mean - test_y
        baseline = np.abs(test_y - model.center).mean()
        all_judge.append(
            dict(
                seed=seed,
                model=kind,
                mae=np.abs(error).mean(),
                rmse=np.sqrt((error**2).mean()),
                baseline=baseline,
                ratio=np.abs(error).mean() / baseline,
            )
        )
    judge = model
    cm, cs = judge.predict([r.smiles for r in cal])
    q = calibrate(cal_y, cm, cs, config["alpha"])
    sim = max_similarity(test_x, reference)
    for alpha in (0.05, 0.1, 0.2, 0.3, 0.4):
        bounds = radius(std, calibrate(cal_y, cm, cs, alpha))
        for m, y, w, u, s in zip(mean, test_y, bounds, std, sim):
            all_test.append(
                dict(seed=seed, alpha=alpha, judge=m, oracle=y, width=2 * w, std=u, similarity=s)
            )
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(text), min(config["sample_size"], len(text)), replace=False)
    distribution_rows.extend(
        dict(seed=seed, model="P_gen", property=r.labels[config["target"]])
        for r in (pools["P_gen"][i] for i in selected)
    )
    seed_all(seed)
    print(f"Seed {seed}: training sequence models", flush=True)
    base, base_nll = pretrain(text, validation, vocab, config, "Transformer", device)
    lm_kinds = ("Transformer",) if config["r0_only"] else ("Transformer", "GRU")
    for kind in lm_kinds:
        lm, nll = base, base_nll
        if kind == "GRU":
            seed_all(seed)
            lm_config = dict(config)
            lm_config["lm_width"] = matched_gru_width(base, len(vocab.tokens), config["lm_depth"])
            lm, nll = pretrain(text, validation, vocab, lm_config, kind, device)
        parameters = sum(p.numel() for p in lm.parameters())
        smiles = draw(lm, config["sample_size"], vocab, config, device)
        predictions = judge.predict(smiles)
        truth = labels(smiles, Oracle(), config["target"])
        distribution_rows.extend(
            dict(seed=seed, model=kind, property=value) for value in truth if np.isfinite(value)
        )
        for unique in (False, True):
            metrics = summarize(smiles, *predictions, truth, q, seen, unique)
            all_lm.append(
                dict(
                    seed=seed,
                    model=kind,
                    nll=nll,
                    parameters=parameters,
                    unique=unique,
                    **metrics,
                )
            )
    prepared = dict(
        quantile=q,
        judge=all_judge,
        generator=all_lm,
        test_predictions=all_test,
        property_distribution=distribution_rows,
    )
    return judge, base, prepared


def save_weights(path: Path, state: dict) -> None:
    """Publish model weights atomically before marking a seed prepared."""
    temporary = path.with_suffix(".part")
    torch.save(state, temporary)
    temporary.replace(path)


def run(config: dict, rows, output: Path, device: str, run_id: str) -> None:
    """Train and record completed seed stages and PPO reward settings."""
    journal = output / "completed_seeds" / run_id
    journal.mkdir(parents=True, exist_ok=True)
    completed = []
    for seed in config["seeds"]:
        checkpoint = journal / f"{seed}.json"
        if checkpoint.is_file():
            print(f"Seed {seed}: reusing completed results", flush=True)
            completed.append(checkpoint)
            continue
        all_rl, all_samples, all_vae, all_es = [], [], [], []
        seed_all(seed)
        pools = split(rows, config["pools"], seed)
        train, val, cal, test = [
            pools[key] for key in ("P_judge_train", "P_val", "P_cal", "P_test")
        ]
        if not all((train, val, cal, test, pools["P_gen"])):
            raise ValueError("At least one required scaffold pool is empty")
        (output / f"split_{seed}.json").write_text(
            json.dumps({key: len(value) for key, value in pools.items()}, indent=2),
            encoding="utf-8",
        )
        text = [row.selfies for row in pools["P_gen"]]
        validation = [row.selfies for row in val]
        seen = {row.smiles for row in pools["P_gen"]}
        vocab = Vocabulary(text)
        reference = fingerprints([row.smiles for row in train])
        progress = journal / f"seed_{seed}"
        progress.mkdir(exist_ok=True)
        prepared_path = progress / "prepared.json"
        weights_dir = output if config["keep_checkpoints"] else progress
        judge_path = weights_dir / f"judge_{seed}.pt"
        base_path = weights_dir / f"transformer_{seed}.pt"
        if prepared_path.is_file():
            print(f"Seed {seed}: reusing fitted judge and Transformer", flush=True)
            prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
            state = torch.load(judge_path, map_location=device, weights_only=True)
            members = []
            for weights in state["weights"]:
                member = Judge("GINE", config["judge_width"], config["judge_depth"]).to(device)
                member.load_state_dict(weights)
                members.append(member.eval())
            judge = Ensemble(members, state["center"], state["scale"], device)
            state = torch.load(base_path, map_location=device, weights_only=True)
            if state["vocabulary"] != vocab.tokens:
                raise ValueError(f"Seed {seed}: saved Transformer vocabulary differs")
            base = LanguageModel(len(vocab.tokens), config, "Transformer").to(device).eval()
            base.load_state_dict(state["weights"])
            del state
        else:
            print(f"Seed {seed}: fitting judge models", flush=True)
            judge, base, prepared = train_seed_models(
                config, pools, reference, text, validation, seen, vocab, seed, device
            )
            save_weights(
                judge_path,
                dict(
                    weights=[m.state_dict() for m in judge.members],
                    center=judge.center,
                    scale=judge.scale,
                ),
            )
            save_weights(base_path, dict(weights=base.state_dict(), vocabulary=vocab.tokens))
            save_json(prepared_path, prepared)
        q = prepared["quantile"]
        all_judge = prepared["judge"]
        all_lm = prepared["generator"]
        all_test = prepared["test_predictions"]
        distribution_rows = prepared["property_distribution"]
        baseline = all_judge[-1]["baseline"]
        regimes = (
            ("R0", 0),
            ("R_oracle", 0),
            ("R1", 0.5),
            ("R1", 1),
            ("R1", 2),
            ("R2", 0),
            ("R3", 0),
        )
        if config["r0_only"]:
            regimes = (("R0", 0),)
        for regime, beta in regimes:
            regime_path = progress / f"{regime}_{beta:g}.json"
            if regime_path.is_file():
                print(f"Seed {seed}: reusing PPO {regime}, beta={beta:g}", flush=True)
                result = json.loads(regime_path.read_text(encoding="utf-8"))
            else:
                print(f"Seed {seed}: PPO {regime}, beta={beta:g}", flush=True)
                logs, points = rl_run(
                    base,
                    judge,
                    vocab,
                    config,
                    device,
                    reference,
                    seen,
                    q,
                    seed,
                    regime,
                    beta,
                    output,
                )
                result = dict(rl=logs, samples=points)
                save_json(regime_path, result)
            all_rl.extend(result["rl"])
            all_samples.extend(result["samples"])
        if not config["r0_only"]:
            known = [s for s in validation if all(t in vocab.ids for t in sf.split_selfies(s))]
            for beta, anneal in ((0.0, False), (0.01, False), (0.01, True)):
                seed_all(seed)
                vae = fit_vae(text, vocab, config, beta, anneal, device)
                result = evaluate_vae(vae, known, vocab, config["max_length"], device)
                all_vae.append(dict(seed=seed, beta=beta, anneal=anneal, **result))
            for step, smiles in enumerate(evolve(vae, vocab, judge.predict, config, device)):
                mean, std = judge.predict(smiles)
                truth = labels(smiles, Oracle(), config["target"])
                all_es.append(
                    dict(seed=seed, step=step, **summarize(smiles, mean, std, truth, q, seen))
                )
        save_json(
            checkpoint,
            dict(
                judge=all_judge,
                generator=all_lm,
                rl=all_rl,
                samples=all_samples,
                vae=all_vae,
                es=all_es,
                test_predictions=all_test,
                property_distribution=distribution_rows,
            ),
        )
        completed.append(checkpoint)
        rebuild_tables(output, completed)
        print(
            f"Seed {seed}: ensemble MAE={all_judge[-1]['mae']:.4f}, mean baseline={baseline:.4f}",
            flush=True,
        )

    rebuild_tables(output, completed)


def identify_run(path: Path, metadata: dict, resume: bool) -> str:
    """Retain the seed journal only for the same experiment and runtime."""
    if not resume:
        run_id = uuid4().hex
        save_json(path, dict(metadata, run_id=run_id))
        return run_id

    if not path.is_file():
        raise ValueError("No run.json in the resume output directory")
    previous = json.loads(path.read_text(encoding="utf-8"))
    run_id = previous.get("run_id")
    if not run_id:
        raise ValueError("This run predates completed-seed resume support")
    for key in metadata.keys() - {"preprocessing_cache_hit"}:
        if previous.get(key) != metadata[key]:
            raise ValueError(f"Cannot resume because {key!r} differs from the saved run")
    if list(previous["config"]["pools"]) != list(metadata["config"]["pools"]):
        raise ValueError("Cannot resume because the scaffold pool order differs")
    return run_id


def main() -> None:
    """Resolve configuration, prepare data and run the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/core.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/zinc250k.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed seeds in the output directory"
    )
    parser.add_argument("--cache-dir", type=Path, help="Share preprocessing between corpus runs")
    parser.add_argument("--r0-only", action="store_true", help="Run the R0 diagnostic only")
    parser.add_argument("--limit", type=int, help="Select this many ZINC rows before cleaning")
    parser.add_argument(
        "--trial", choices=("fewer_labels", "lower_kl", "longer", "higher_lr", "smaller_judge")
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    fast = config.pop("fast")
    if args.fast:
        config.update(fast)
    if args.trial == "fewer_labels":
        config["pools"]["P_judge_train"] = max(8, config["pools"]["P_judge_train"] // 5)
    elif args.trial == "lower_kl":
        config["kl"] /= 10
    elif args.trial == "longer":
        config["rl_steps"] *= 2
    elif args.trial == "higher_lr":
        config["lr"] *= 3
    elif args.trial == "smaller_judge":
        config["judge_width"] //= 2
        config["judge_depth"] = max(1, config["judge_depth"] - 1)
    torch.set_num_threads(1 if args.fast else min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() and not args.fast else "cpu"
    RDLogger.DisableLog("rdApp.error")
    if args.fast:
        raw = smoke_smiles()
    else:
        with args.data.open(encoding="utf-8", newline="") as handle:
            raw = [row["smiles"] for row in csv.DictReader(handle)]
    if args.limit is not None:
        if args.fast or args.limit < 50 or args.limit > len(raw):
            parser.error("--limit requires a ZINC corpus and a valid sample size of at least 50")
        indices = np.random.default_rng(2026).choice(len(raw), args.limit, replace=False)
        raw = [raw[i] for i in indices]
    data_hash = hashlib.sha256("\n".join(raw).encode("utf-8")).hexdigest()
    print(f"Preparing experiment on {device}", flush=True)
    cache_hit = None
    if args.fast and args.cache_dir is None:
        rows, config["max_length"] = clean(raw, Oracle())
    else:
        cache_dir = args.cache_dir or args.data.parent / "preprocessed"
        rows, config["max_length"], cache_hit = cached_clean(raw, data_hash, cache_dir)
    print(f"Prepared {len(rows):,} molecules (cache hit: {cache_hit})", flush=True)
    config["max_length"] += 1
    if (args.trial or args.limit or args.r0_only) and args.output is None:
        parser.error("Specify a separate --output for diagnostic and subset runs")
    output = args.output or Path("experiments/fast" if args.fast else "experiments/full")
    output.mkdir(parents=True, exist_ok=True)
    config["keep_checkpoints"] = not args.fast
    config["r0_only"] = args.r0_only
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    metadata = dict(
        config=config,
        git=git.stdout.strip() or None,
        fast=args.fast,
        device=device,
        accelerator=torch.cuda.get_device_name(0) if device == "cuda" else None,
        python=platform.python_version(),
        cleaned=len(rows),
        selfies_length_cap=config["max_length"] - 1,
        data_sha256=data_hash,
        preprocessing_cache_hit=cache_hit,
        data_limit=args.limit,
        trial=args.trial,
        packages={
            p: version(p)
            for p in ("torch", "torch-geometric", "rdkit", "selfies", "numpy", "matplotlib")
        },
    )
    try:
        run_id = identify_run(output / "run.json", metadata, args.resume)
    except ValueError as exc:
        parser.error(str(exc))
    run(config, rows, output, device, run_id)
    print(f"Completed {len(config['seeds'])} seeds on {device}: {output}", flush=True)


if __name__ == "__main__":
    main()
