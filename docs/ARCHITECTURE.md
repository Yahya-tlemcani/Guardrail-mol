# Architecture

Le pipeline canonise les SMILES, vérifie la conversion SELFIES et répartit les molécules selon leur scaffold Bemis–Murcko. Le GNN reçoit les graphes et les étiquettes recalculées par RDKit. Le générateur reçoit le texte SELFIES.

Le calcul de la récompense et l'évaluation ont des interfaces distinctes. L'oracle appartient à l'évaluation, au régime de référence et au recalibrage avec budget explicite.
