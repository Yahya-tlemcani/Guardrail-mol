# Soutenance — démonstration en cinq minutes

## Avant la présentation

Depuis la racine du dépôt, installer le cœur avec `pip install -e .`.
Les checkpoints du pilote sont générés avec la commande ci-dessous si nécessaire.
Sur le poste de développement ils sont déjà présents.

```sh
python scripts/download_data.py
python scripts/run_experiment.py --config configs/zinc_pilot.yaml --limit 1200 --output experiments/demo_pilot
python scripts/demo.py --run experiments/demo_pilot
```

Pour utiliser les checkpoints historiques déjà présents localement, lancer `python scripts/demo.py`.

## Version visuelle hors ligne

Depuis la racine du dépôt, exécuter `python scripts/demo.py --html GuardRail-Mol-demo.html`
et ouvrir le fichier produit dans un navigateur. Avec un nouveau pilote, ajouter
`--run experiments/demo_pilot`. Le navigateur affiche les résultats calculés au moment
de l’export. Le fichier autonome contient les dessins RDKit et fonctionne hors ligne.

1. Choisir une sortie du Transformer et comparer les deux scores.
2. Choisir « Contrôle » puis « Afficher la décision ». Pour la graine 11 du pilote
   enregistré, la largeur de 6,164 et la similarité de 0,11 entraînent l’abstention.
3. Choisir « Exemple du test » si disponible. Le script sélectionne le premier exemple
   de P_test qui satisfait les deux seuils. Il illustre une acceptation individuelle.

Les exemples utilisent le Transformer avant PPO et la calibration initiale.
Pour étudier le dernier lot R3, exécuter `python scripts/check_coverage.py`.

## Déroulement oral

1. **Première minute — problème scientifique.** Une politique de génération optimise un juge appris. RDKit fournit un oracle QED calculable. Notre expérience mesure l'écart entre les deux sur les mêmes molécules.
2. **Deuxième minute — démonstration.** Lancer le script de démonstration. Lire les prédictions, le QED exact, les intervalles conformaux et la décision d'abstention. Le pilote peut donner des intervalles très larges, ce qui indique l'incertitude.
3. **Troisième minute — résultats.** Montrer F1 et F2 du pilote. L'écart R0 passe de 0,3703 à 0,3835, mais le juge reste quasiment stable. Le recalibrage atteint une couverture moyenne de 90,97 % avec 96 requêtes par graine.
4. **Quatrième minute — efficacité et apprentissage continu.** Présenter le tableau de distillation, INT8 et replay. Le petit modèle réduit la taille, tandis que le replay limite l'oubli dans ce pilote.
5. **Cinquième minute — confidentialité et agent.** Présenter les résultats FedAvg, DP, récupération TF-IDF et attaques simulées. La politique déterministe applique une liste d'outils autorisés et un budget oracle. Montrer le résultat LoRA miniature et préciser les limites du corpus réduit.

## Questions probables du jury

- **Pourquoi des scaffolds disjoints ?** Pour mesurer la généralisation à des familles structurelles différentes et éviter les fuites de données.
- **Le reward hacking est-il prouvé ?** Le pilote montre un écart marqué et qui se creuse légèrement, avec un score du juge presque stable. Une hausse robuste du score reste à démontrer.
- **Pourquoi des intervalles conformaux ?** Leur couverture marginale repose sur l'échangeabilité. Le décalage induit par PPO peut altérer la couverture; le recalibrage utilise un budget oracle mesuré.
- **Pourquoi la confidentialité différentielle ?** Le bruit calibré sur les gradients individuels limite la contribution d'un exemple. Le mécanisme évalué utilise la composition zCDP et un scénario de taille réduite.
- **Pourquoi parler de LoRA avec un si petit modèle ?** L'expérience mesure l'adaptation à faible rang sur un Transformer formé sur des traces synthétiques. QLoRA d'un LLM préentraîné a été différé faute de ressources.
- **Pourquoi l'expérience complète est-elle inachevée ?** Les sessions T4 ont atteint leurs limites d'utilisation. Les expériences reproductibles réduites sont disponibles et le pipeline complet conserve des checkpoints.

Voir [RESULTS_PILOT.md](RESULTS_PILOT.md) et [RESULTS_DEFENSE.md](RESULTS_DEFENSE.md).
