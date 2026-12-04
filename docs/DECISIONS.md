# Décisions

- Le projet réside dans un sous-dossier dédié pour préserver les projets déjà présents.
- Le smoke test utilise des structures simples locales. Cette option évite le téléchargement de ZINC250k à chaque test et ne fournit aucune estimation des performances sur ZINC250k.
- Un scaffold vide forme un groupe partagé par toutes les molécules acycliques. Les tailles de pools sont donc des cibles approximatives.

- Le téléchargement utilise le dépôt d’origine tel qu’il est hébergé sous l’organisation the-matter-lab. Le script vérifie la taille exacte et le SHA-256 du CSV avant de le remplacer.
- Les propriétés sont recalculées par RDKit dès le nettoyage. Le rapport utilise QED comme expérience principale et la configuration autorise logP ou TPSA.
- Le GRU partage la largeur et la profondeur du Transformer. Le nombre total de paramètres diffère selon l’architecture. La comparaison à nombre de paramètres strictement apparié reste ouverte.
- Les séquences de validation contenant des tokens absents de P_gen sont écartées du calcul de la NLL. Le vocabulaire repose exclusivement sur P_gen.
- Le facteur d’échelle conformal inclut le même epsilon pendant la calibration et l’inférence. Un rang supérieur à la taille de l’échantillon produit un intervalle infini. R2 et R3 s’abstiennent lorsque sa largeur dépasse le seuil. Une couverture élevée doit donc être lue avec les courbes de risque et d’acceptation.
- La diversité est calculée sur un sous-échantillon reproductible de 512 molécules au plus. Les statistiques de descripteurs portent sur les molécules valides. Le taux de validité est mesuré sur tous les tirages.
- Les graines sont fixées pour Python, NumPy et Torch. Torch signale les opérations GPU sans implémentation déterministe. Des résultats légèrement différents restent possibles selon le matériel et les versions logicielles.
- Le pilote ZINC250k a démarré sur le commit `51e9b58`. Le smoke test suivant inclut la vérification des log-probabilités de rollout et une graine d’évaluation appariée par itération. Comparer les régimes à l’intérieur d’une même exécution.
- Le protocole ZINC250k complet, la vérification sur T4 et le balayage PPO sur le corpus complet sont **NOT RUN**. Le poste local ne fournit pas de GPU CUDA. Les figures du smoke test et du pilote ne valident pas les objectifs de performance à l’échelle cible.
