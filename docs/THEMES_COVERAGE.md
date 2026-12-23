# Couverture du référentiel

| Thème | Module | Expérience | Statut |
|---|---|---|---|
| 1 Transformers | Générateur | Transformer et GRU | Smoke et pilote mesurés |
| 2 LLM et PEFT | Palier 5 | LoRA sur Transformer miniature | Mesuré (QLoRA LLM préentraîné non exécuté) |
| 3 RAG | Palier 5 | Agent et récupération | Démonstration locale mesurée |
| 5 VAE | Générateur | Ablation KL, interpolation et ES | Smoke et pilote mesurés |
| 6 GNN | Juge | GINE, GCN et GAT | Smoke et pilote mesurés |
| 7 RL | PPO | Écart juge–oracle | Smoke et pilote mesurés |
| 8 Auto-supervision | Palier 2 | Efficacité des étiquettes | Pilote trois graines mesuré |
| 9 Fiabilité | Juge | Couverture, décalage, OOD | Smoke et pilote mesurés |
| 10 Fédéré et confidentialité | Palier 4 | FedAvg et DP | Pilote trois graines mesuré |
| 11 Adversarial | PPO, paliers 4 et 5 | Écart, MIA, injections | Smoke et pilote mesurés |
| 12 Efficacité | Palier 2 | Distillation et INT8 | Pilote trois graines mesuré |
| 13 Continuel | Palier 3 | EWC, replay et BWT | Pilote trois graines mesuré |

Le protocole complet de validation du palier 1 reste à exécuter sur ZINC250k.

Pour la soutenance, le protocole complet est différé. Les résultats complémentaires sont disponibles dans [RESULTS_DEFENSE.md](RESULTS_DEFENSE.md).
