# Décisions

- Le projet réside dans un sous-dossier dédié pour préserver les projets déjà présents.
- Le smoke test utilise des structures simples locales. Cette option évite le téléchargement de ZINC250k à chaque test et ne fournit aucune estimation des performances sur ZINC250k.
- Un scaffold vide forme un groupe partagé par toutes les molécules acycliques. Les tailles de pools sont donc des cibles approximatives.

- Le téléchargement utilise le dépôt d’origine tel qu’il est hébergé sous l’organisation the-matter-lab. Le script vérifie la taille exacte et le SHA-256 du CSV avant de le remplacer.
- Les propriétés sont recalculées par RDKit dès le nettoyage. Le rapport utilise QED comme expérience principale et la configuration autorise logP ou TPSA.
- La largeur du GRU minimise l’écart entre son nombre de paramètres et celui du Transformer. Le pilote lancé antérieurement compare les deux modèles à largeur et profondeur identiques.
- Les séquences de validation contenant des tokens absents de P_gen sont écartées du calcul de la NLL. Le vocabulaire repose exclusivement sur P_gen.
- Le facteur d’échelle conformal inclut le même epsilon pendant la calibration et l’inférence. Un rang supérieur à la taille de l’échantillon produit un intervalle infini. R2 et R3 s’abstiennent lorsque sa largeur dépasse le seuil. Une couverture élevée doit donc être lue avec les courbes de risque et d’acceptation.
- La diversité est calculée sur un sous-échantillon reproductible de 512 molécules au plus. Les statistiques de descripteurs portent sur les molécules valides. Le taux de validité est mesuré sur tous les tirages.
- Les graines sont fixées pour Python, NumPy et Torch. Torch signale les opérations GPU sans implémentation déterministe. Des résultats légèrement différents restent possibles selon le matériel et les versions logicielles.
- Le pilote ZINC250k a démarré sur le commit `51e9b58`. Le smoke test suivant inclut la vérification des log-probabilités de rollout et une graine d’évaluation appariée par itération. Comparer les régimes à l’intérieur d’une même exécution.
- Le protocole ZINC250k complet, la vérification sur T4 et le balayage PPO sur le corpus complet sont **NOT RUN**. Le poste local ne fournit pas de GPU CUDA. Les figures du smoke test et du pilote ne valident pas les objectifs de performance à l’échelle cible.

- Les étapes de préparation, d’entraînement et d’évaluation partagent une commande orchestratrice afin de réutiliser la même partition par graine. Les fonctions restent appelables séparément depuis les modules Python.
- La couverture sur P_test est empirique. Une répartition par scaffolds peut créer un décalage entre calibration et test dès avant l’optimisation. La propriété d’échangeabilité doit être examinée avant d’interpréter un écart à la couverture nominale.
- Les cinq variantes PPO ont été exécutées sur le corpus local. Les mesures du pilote ZINC et du corpus local restent distinctes.
- Les dépendances du cœur ont été vérifiées sur Python 3.11 sous Windows. Les dépendances des paliers ultérieurs, le notebook Colab et les durées sur T4 restent à vérifier.

## Adaptation au délai de soutenance

- Le protocole intégral reste différé à la suite des limites GPU et du délai. Les paliers complémentaires utilisent un échantillon ZINC de 1 200 lignes, trois graines et des modèles graphes réduits.
- FedAvg est simulé localement. La confidentialité utilise un GNN dense et le mécanisme gaussien sur gradients individuels. Le budget est conditionnel à une partition et à des dimensions fixées publiquement.
- L'agent utilise une récupération TF-IDF et une politique déterministe sur quatre cas synthétiques, avec action de suppression simulée. Les résultats ne permettent pas de généraliser aux LLM.

- Le téléchargement de SmolLM2-135M a été interrompu après un avertissement d’espace disque insuffisant. Une adaptation LoRA sur un Transformer miniature préentraîné sur traces synthétiques fournit une démonstration mesurée. QLoRA sur un modèle ouvert demeure à exécuter.
