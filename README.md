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
