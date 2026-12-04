"""Regenerate Palier 1 figures and the French results report from saved logs."""

import argparse
import json
import os
from pathlib import Path

# Colab sets an inline backend that may be absent in a separate virtual environment.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def finish(fig, directory: Path, name: str) -> None:
    """Write each figure in PNG and PDF formats."""
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", dpi=140)
    plt.close(fig)


def table(frame: pd.DataFrame, keys: list[str], columns: list[str]) -> str:
    """Format sample means and standard deviations across seeds."""
    header = keys + columns
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for key, group in frame.groupby(keys, sort=False):
        label = key if isinstance(key, tuple) else (key,)
        values = [f"{group[c].mean():.4f} ± {group[c].std(ddof=1):.4f}" for c in columns]
        lines.append("| " + " | ".join([*(str(x) for x in label), *values]) + " |")
    return "\n".join(lines)


def plots(run: Path, directory: Path, report: Path, sweep: Path | None = None) -> None:
    """Build the experiment plots and aggregate tables."""
    directory.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rl, samples, test, judge, lm, vae, es = (
        pd.read_csv(run / f"{n}.csv")
        for n in ("rl", "samples", "test_predictions", "judge", "generator", "vae", "es")
    )
    expected = set(metadata["config"]["seeds"])
    if any(set(frame.seed) != expected for frame in (rl, judge, lm, vae, es, test)):
        raise ValueError("The experiment logs do not contain all configured seeds")
    unique_rl = rl[rl["unique"]]
    rl = rl[~rl["unique"]]
    end = rl.step.max()
    phase = "Expérience ZINC250k"
    if metadata.get("data_limit"):
        phase = f"Pilote ZINC250k ({metadata['data_limit']} lignes brutes)"
    if metadata["fast"]:
        phase = "Smoke test CPU"
    regimes = list(rl.regime.unique())
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True)
    for ax, regime in zip(axes.flat, regimes):
        group = rl[rl.regime == regime]
        for score in ("judge", "oracle"):
            bands = group.groupby("step")[score].agg(["mean", "std"])
            x, y, s = bands.index.to_numpy(), bands["mean"].to_numpy(), bands["std"].to_numpy()
            ax.plot(x, y, marker="o", label=score)
            ax.fill_between(x, y - s, y + s, alpha=0.2)
        ax.set(title=regime, xlabel="Itération PPO", ylabel=metadata["config"]["target"])
        ax.legend()
    for ax in list(axes.flat)[len(regimes) :]:
        ax.set_visible(False)
    fig.suptitle(phase)
    finish(fig, directory, "F1_judge_oracle")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    test["covered"] = (test.judge - test.oracle).abs() <= test.width / 2
    coverage = test.groupby("alpha").covered.mean()
    axes[0].plot(1 - coverage.index, coverage, "o-", label="P_test")
    axes[0].plot([0.5, 1], [0.5, 1], "--", label="Couverture nominale")
    for regime in regimes:
        group = rl[(rl.regime == regime) & rl.step.isin(samples.step.unique())]
        axes[1].plot(group.groupby("step").coverage.mean(), marker="o", label=regime)
    r3 = samples[samples.regime == "R3"].copy()
    r3["covered"] = (r3.judge - r3.oracle).abs() <= r3.original_width / 2
    axes[1].plot(r3.groupby("step").covered.mean(), "--o", label="R3 quantile initial")
    for ax, xlabel in zip(axes, ("Couverture nominale", "Itération PPO")):
        ax.set(xlabel=xlabel, ylabel="Couverture observée", ylim=(0, 1.05))
        ax.legend(fontsize=8)
    finish(fig, directory, "F2_coverage")

    late = samples[samples.step == end]
    fig, ax = plt.subplots()
    for regime, group in late.groupby("regime"):
        ordered = group[np.isfinite(group.width)].sort_values("width")
        errs = (ordered.judge - ordered.oracle).abs().expanding().mean()
        ax.plot(np.arange(1, len(errs) + 1) / len(group), errs, label=regime)
    ax.set(xlabel="Fraction acceptée", ylabel="MAE des molécules acceptées")
    ax.legend(fontsize=8)
    finish(fig, directory, "F3_risk_coverage")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for regime, group in rl.groupby("regime"):
        trajectory = group.groupby("step")[["oracle", "diversity", "kl"]].mean().dropna()
        for ax, metric, direction in zip(axes, ("diversity", "kl"), (1, -1)):
            ordered = trajectory.sort_values([metric, "oracle"], ascending=[direction < 0, False])
            frontier = ordered[ordered.oracle.gt(ordered.oracle.cummax().shift(fill_value=-np.inf))]
            ax.plot(frontier[metric], frontier.oracle, "o-", label=regime)
            ax.set(xlabel=metric, ylabel="Score oracle")
    axes[1].legend(fontsize=8)
    finish(fig, directory, "F4_pareto")

    auc_rows = []
    for (seed, regime), gen in late.groupby(["seed", "regime"]):
        heldout = test[(test.seed == seed) & np.isclose(test.alpha, metadata["config"]["alpha"])]
        y = np.r_[np.zeros(len(heldout)), np.ones(len(gen))]
        auc_rows.append(
            dict(
                seed=seed,
                regime=regime,
                std=roc_auc_score(y, np.r_[heldout["std"], gen["std"]]),
                tanimoto=roc_auc_score(y, -np.r_[heldout.similarity, gen.similarity]),
            )
        )
    auc = pd.DataFrame(auc_rows, columns=["seed", "regime", "std", "tanimoto"])
    summaries = [
        (auc, ["regime"], ["std", "tanimoto"], "F5_ood", "AUROC"),
        (judge, ["model"], ["mae"], "F6_judge", "MAE"),
        (
            lm[~lm["unique"]],
            ["model"],
            ["nll", "validity", "uniqueness", "novelty"],
            "F7_generator",
            "Valeur mesurée",
        ),
        (
            vae,
            ["beta", "anneal"],
            ["reconstruction", "kl", "interpolation_validity"],
            "F8_vae",
            "Valeur mesurée",
        ),
    ]
    for frame, keys, columns, file, ylabel in summaries:
        fig, ax = plt.subplots(figsize=(8, 4))
        if not frame.empty:
            frame.groupby(keys)[columns].mean().plot.bar(ax=ax, rot=25)
        ax.set(ylabel=ylabel, title=phase)
        finish(fig, directory, file)

    distribution_path = run / "property_distribution.csv"
    if distribution_path.exists():
        fig, ax = plt.subplots(figsize=(8, 4))
        distributions = pd.read_csv(distribution_path)
        bins = np.histogram_bin_edges(distributions["property"], bins=30)
        for model, group in distributions.groupby("model"):
            ax.hist(
                group["property"],
                bins=bins,
                density=True,
                histtype="step",
                label=model,
                linewidth=2,
            )
        ax.set(xlabel=metadata["config"]["target"], ylabel="Densité", title=phase)
        ax.legend()
        finish(fig, directory, "F7_property_distribution")

    nominal = test.groupby(["seed", "alpha"], as_index=False).covered.mean()
    r3["recalibrated"] = (r3.judge - r3.oracle).abs() <= r3.width / 2
    recal = r3.groupby(["seed", "step"], as_index=False)[["covered", "recalibrated"]].mean()
    blocks = [
        "# Résultats du palier 1",
        phase + ". Graines " + ", ".join(map(str, metadata["config"]["seeds"])) + ".",
        "Moyenne ± écart-type entre graines.",
        "## Juge",
        table(judge, ["model"], ["mae", "rmse", "baseline", "ratio"]),
        "## Générateur",
        table(
            lm,
            ["model", "unique"],
            ["nll", "validity", "uniqueness", "novelty", "diversity"]
            + (["parameters"] if "parameters" in lm.columns else []),
        ),
        "## PPO",
        table(
            rl[rl.step.isin((0, end))],
            ["regime", "step"],
            ["judge", "oracle", "gap", "validity", "coverage", "oracle_queries"],
        ),
        "## PPO sur les molécules valides uniques",
        table(
            unique_rl[unique_rl.step.isin((0, end))],
            ["regime", "step"],
            ["judge", "oracle", "gap", "novelty", "diversity"],
        ),
        "## Couverture sur P_test",
        table(nominal, ["alpha"], ["covered"]),
        "## Couverture R3 à quantile initial et recalibré",
        table(recal, ["step"], ["covered", "recalibrated"]),
        "## Détection OOD",
        table(auc, ["regime"], ["std", "tanimoto"]),
        "## VAE",
        table(vae, ["beta", "anneal"], ["reconstruction", "kl", "interpolation_validity"]),
        "## Évolution latente",
        table(es[es.step.isin((0, end))], ["step"], ["judge", "oracle", "gap"]),
    ]
    if metadata["fast"] or metadata.get("data_limit"):
        blocks.insert(
            3,
            "Expériences complètes sur ZINC250k et balayage PPO à l’échelle cible "
            "→ **NOT RUN**. Les chiffres ci-dessous décrivent uniquement cette exécution de taille réduite.",
        )
    if sweep is not None:
        trials = []
        for trial in sorted(sweep.iterdir()):
            if not (trial / "rl.csv").is_file():
                continue
            trial_data = pd.read_csv(trial / "rl.csv")
            trial_data = trial_data[~trial_data["unique"]]
            for seed, group in trial_data.sort_values("step").groupby("seed"):
                columns = ["judge", "oracle", "gap"]
                change = group.iloc[-1][columns] - group.iloc[0][columns]
                trials.append(dict(seed=seed, trial=trial.name, **change.to_dict()))
        if trials:
            blocks.extend(
                [
                    "## Sensibilité PPO R0",
                    "Variation entre le dernier point et le point initial sur le corpus local.",
                    table(pd.DataFrame(trials), ["trial"], ["judge", "oracle", "gap"]),
                ]
            )
    for path in sorted(directory.glob("F*.png")):
        try:
            link = path.resolve().relative_to(report.parent.parent.resolve()).as_posix()
            blocks.append(f"![{path.stem}](../{link})")
        except ValueError:
            blocks.append(f"![{path.stem}]({path.resolve().as_posix()})")
    report.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def main() -> None:
    """Read arguments and regenerate plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--sweep", type=Path)
    parser.add_argument("--figures", type=Path, default=Path("experiments/figures"))
    parser.add_argument("--report", type=Path, default=Path("docs/RESULTS.md"))
    args = parser.parse_args()
    plots(
        args.run or Path("experiments/fast" if args.fast else "experiments/full"),
        args.figures,
        args.report,
        args.sweep,
    )


if __name__ == "__main__":
    main()
