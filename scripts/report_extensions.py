"""Generate the compact defense report and plots from actual experiment logs."""

import argparse
import json
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import pandas as pd


def table(frame, group, metrics):
    """Render grouped means and sample standard deviations."""
    summary = frame.groupby(group, dropna=False)[metrics].agg(["mean", "std"])
    header = group + metrics
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for key, row in summary.iterrows():
        keys = key if isinstance(key, tuple) else (key,)
        vals = [f"{row[(m, 'mean')]:.4g} ± {row[(m, 'std')]:.3g}" for m in metrics]
        lines.append("| " + " | ".join([*(str(k) for k in keys), *vals]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("experiments/defense/extensions.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/RESULTS_DEFENSE.md"))
    args = parser.parse_args()
    results = json.loads(args.run.read_text(encoding="utf-8"))
    if len(results["ssl_loss"]) != len(results["seeds"]):
        raise ValueError("Run is incomplete")
    figures = args.run.parent / "figures"
    figures.mkdir(exist_ok=True)
    ssl = pd.DataFrame(results["label_efficiency"])
    compact = pd.DataFrame(results["compression"])
    cl = pd.DataFrame(results["continual"])
    fed = pd.DataFrame(results["federated"])
    fed["budget"] = fed["epsilon"].map(lambda x: f"{x:g}" if pd.notna(x) else "∞ / sans DP")
    sec = pd.DataFrame(results["security"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for method, group in ssl.groupby("method"):
        series = group.groupby("fraction").mae.agg(["mean", "std"])
        axes[0, 0].errorbar(
            series.index * 100, series["mean"], yerr=series["std"], marker="o", label=method
        )
    axes[0, 0].set(
        xscale="log", xlabel="Étiquettes (%)", ylabel="MAE QED", title="Auto-supervision"
    )
    axes[0, 0].legend()
    compact.groupby("model").mae.mean().plot.bar(ax=axes[0, 1], title="Compression (MAE)", rot=0)
    cl[(cl.stage == 2)].groupby(["method", "task"]).mae.mean().unstack().plot.bar(
        ax=axes[1, 0], title="Apprentissage continu, MAE finale", rot=0
    )
    dp = fed[fed.method == "dp_full_batch"]
    dp.groupby("budget").mae.mean().plot.bar(ax=axes[1, 1], title="Confidentialité et MAE", rot=0)
    fig.tight_layout()
    fig.savefig(figures / "extensions.png", dpi=160)
    fig.savefig(figures / "extensions.pdf")
    plt.close(fig)
    bwt = []
    for (seed, method), group in cl[cl.method != "joint"].groupby(["seed", "method"]):
        initial = group[(group.stage == 0) & (group.task == "qed")].mae.iloc[0]
        final = group[(group.stage == 2) & (group.task == "qed")].mae.iloc[0]
        log_initial = group[(group.stage == 1) & (group.task == "logp")].mae.iloc[0]
        log_final = group[(group.stage == 2) & (group.task == "logp")].mae.iloc[0]
        bwt.append(
            dict(
                seed=seed, method=method, bwt_qed=initial - final, bwt_logp=log_initial - log_final
            )
        )
    blocks = [
        "# Résultats complémentaires pour la soutenance",
        f"Corpus de {results['raw_count']} SMILES bruts, graines {results['seeds']}. Moyenne ± écart-type. Le pilote Palier 1 est présenté dans RESULTS_PILOT.md.",
        "## Auto-supervision",
        table(ssl, ["method", "fraction"], ["mae"]),
        "## Distillation et quantification",
        table(compact, ["model"], ["mae", "coverage", "bytes", "latency_ms"]),
        "La latence inclut les lots préconstruits et la prédiction. La quantification est dynamique et partielle.",
        "## Apprentissage continu",
        table(cl, ["method", "stage", "task"], ["mae"]),
        "Transfert arrière (variation de l'opposé de la MAE par tâche).",
        table(pd.DataFrame(bwt), ["method"], ["bwt_qed", "bwt_logp"]),
        "## Apprentissage fédéré et confidentialité",
        table(fed, ["method", "budget"], ["mae", "mia_auc"]),
        "Le mécanisme DP utilise des gradients individuels et une comptabilité zCDP sur lots complets (delta=1e-5). Les expériences mesurent un scénario réduit.",
        "## Récupération et sécurité",
        table(sec[sec.attack], ["defended"], ["attack_success", "oracle_calls", "task_success"]),
        "Quatre scénarios synthétiques, planificateur déterministe et outils simulés. QLoRA sur LLM ouvert reste NOT RUN.",
        "![Résultats](../experiments/defense/figures/extensions.png)",
    ]
    lora_path = args.run.parent / "trace_lora.json"
    if lora_path.is_file():
        lora = pd.DataFrame(json.loads(lora_path.read_text(encoding="utf-8")))
        lora["model"] = "Transformer miniature + LoRA"
        blocks.extend(
            [
                "## Adaptation à faible rang",
                table(
                    lora, ["model"], ["before", "after", "parameters", "trainable", "adapter_bytes"]
                ),
                "Préentraînement sur huit traces synthétiques, adaptation sur six traces et deux "
                "requêtes de test par graine. Le modèle miniature illustre LoRA. La validation "
                "QLoRA d’un LLM préentraîné reste à réaliser.",
            ]
        )
    args.output.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
