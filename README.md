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
```

Pour le corpus ZINC250k, exécuter `python scripts/download_data.py`, puis `python scripts/run_experiment.py`. Les paramètres sont enregistrés dans `configs/core.yaml`.

Voir [Architecture](docs/ARCHITECTURE.md), [Décisions](docs/DECISIONS.md) et [Résultats](docs/RESULTS.md).
