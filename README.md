# GuardRail-Mol

GuardRail-Mol étudie l'écart entre un score moléculaire prédit et un descripteur calculé par RDKit. Le protocole compare les deux scores sur les mêmes molécules pendant l'optimisation du générateur.

Le périmètre se limite à QED, logP de Crippen et TPSA, pour des expériences in silico. Voir [Éthique](docs/ETHICS.md).

## Installation

Utiliser Python 3.10 ou 3.11 depuis la racine du projet.

```sh
python -m pip install -e .
python -m pytest
python scripts/download_data.py --fast
python scripts/run_experiment.py --fast
python scripts/make_figures.py --fast
```

## Expérience ZINC250k

```sh
python scripts/download_data.py
python scripts/run_experiment.py
python scripts/make_figures.py
```

La configuration complète se trouve dans `configs/core.yaml`. Le programme sélectionne CUDA si disponible et conserve les poids et les journaux par exécution. Le notebook Colab cible un GPU T4 et utilise Drive pour conserver les poids de modèle.

Le pilote charge un échantillon déterministe de ZINC250k et réduit la capacité des modèles et la durée d’entraînement.

```sh
python scripts/run_experiment.py --config configs/zinc_pilot.yaml --limit 1200 --output experiments/zinc_pilot
python scripts/make_figures.py --run experiments/zinc_pilot --figures experiments/figures/pilot --report docs/RESULTS_PILOT.md
```

Les variantes `fewer_labels`, `lower_kl`, `longer`, `higher_lr` et `smaller_judge` s’exécutent avec `--r0-only --trial NOM --output experiments/sweep/NOM`. Ajouter `--fast` pour la version locale de diagnostic. Le générateur de rapport accepte `--sweep experiments/sweep`.

Voir [Architecture](docs/ARCHITECTURE.md), [Décisions](docs/DECISIONS.md) et [Résultats du smoke](docs/RESULTS.md) et [Résultats du pilote](docs/RESULTS_PILOT.md).

Les exécutions sur corpus réutilisent le prétraitement dans `data/preprocessed/`. Dans Colab, le notebook place ce cache dans Drive. Pour partager un cache entre exécutions dans un autre dossier, utiliser `--cache-dir CHEMIN`. Le cache est associé à l’empreinte du corpus et aux versions de RDKit, SELFIES et NumPy.


## Présenter le pilote en cinq minutes

1. **0:00–1:00 · Problème.** Le générateur reçoit la note d’un juge GNN. RDKit calcule indépendamment le QED sur les mêmes molécules. Expliquer pourquoi un écart peut exister dès le premier tirage, avant l’optimisation PPO.
2. **1:00–2:00 · Protocole.** Présenter l’échantillon de 1 200 lignes ZINC250k et les trois graines (11, 22, 33). Les scaffolds sont disjoints entre les pools. Le MAE moyen du juge sur le test est de 0,1116, contre 0,1153 pour la prédiction par la moyenne du train.
3. **2:00–3:30 · Courbe centrale.** Afficher [la figure F1](experiments/figures/pilot/F1_judge_oracle.pdf). Dans R0, l’écart juge–oracle passe de 0,3703 à 0,3835. Le score du juge reste proche de 0,74 et le score oracle baisse de 0,3691 à 0,3563. Ce pilote ne permet pas de conclure que PPO apprend à maximiser une erreur du juge.
4. **3:30–4:30 · Couverture.** Afficher [la figure F2](experiments/figures/pilot/F2_coverage.pdf). En fin de pilote, R3 couvre 90,97 % des molécules valides évaluées en moyenne, avec 96 requêtes oracle de recalibrage par graine. Comparer la couverture aux [courbes de risque et de couverture](experiments/figures/pilot/F3_risk_coverage.pdf) pour discuter le compromis avec l’abstention.
5. **4:30–5:00 · Limite.** Le pilote vérifie le fonctionnement du protocole à petite échelle. Le run ZINC250k complet a été interrompu dans Colab. Gate M1 reste ouvert tant que les résultats requis sur le corpus complet ne sont pas disponibles.

[Rapport chiffré du pilote](docs/RESULTS_PILOT.md)


## Reprendre une exécution interrompue

Relancer la même commande avec le même dossier de sortie et l’option `--resume`.
Dans le notebook Colab, remplacer `RESUME=()` par `RESUME=(--resume)` avant de
relancer la cellule du protocole complet. Le script réutilise les graines entièrement
terminées et reconstruit les tableaux CSV. Pour une graine incomplète, il réutilise
le juge et le Transformer enregistrés ainsi que les régimes PPO terminés. Un régime
PPO interrompu reprend au début de ce régime. La reprise vérifie le corpus, la configuration, la révision Git et l’environnement
logiciel et matériel enregistré. Les anciennes exécutions créées sans journal de graines
peuvent servir de résultats partiels, mais leur graine en cours ne peut pas être reprise.

## Parcours accéléré pour la soutenance

```sh
python scripts/run_extensions.py
python scripts/trace_lora.py
python scripts/report_extensions.py
```

[Résultats complémentaires](docs/RESULTS_DEFENSE.md) et [couverture du référentiel](docs/THEMES_COVERAGE.md). Le protocole intégral reste différé.

[Déroulement de la démonstration et questions du jury](docs/DEMO.md).

## Couverture et abstention

Sur les mêmes sorties R3 à l’étape 6, la couverture moyenne passe de 69,40 % à
90,97 % en changeant le quantile. Les 189 sorties valides des trois graines
restent toutes sous le seuil de similarité de 0,35. Ce contrôle utilise les
journaux fournis dans le dépôt et fonctionne sans réentraîner les modèles.

```sh
python scripts/check_coverage.py
```
