# Résultats complémentaires pour la soutenance

Corpus de 1200 SMILES bruts, graines [11, 22, 33]. Moyenne ± écart-type. Le pilote Palier 1 est présenté dans RESULTS_PILOT.md.

## Auto-supervision

| method | fraction | mae |
| --- | --- | --- |
| scratch | 0.01 | 0.1246 ± 0.0179 |
| scratch | 0.1 | 0.1064 ± 0.00381 |
| scratch | 1.0 | 0.1086 ± 0.00396 |
| ssl | 0.01 | 0.1179 ± 0.00278 |
| ssl | 0.1 | 0.1017 ± 0.00336 |
| ssl | 1.0 | 0.1043 ± 0.00554 |

## Distillation et quantification

| model | mae | coverage | bytes | latency_ms |
| --- | --- | --- | --- | --- |
| ensemble | 0.1082 ± 0.00252 | 0.9111 ± 0.0459 | 9.629e+04 ± 0 | 30.94 ± 2.24 |
| int8 | 0.1091 ± 0.0034 | 0.875 ± 0.0546 | 1.925e+04 ± 0 | 16.03 ± 3.85 |
| student | 0.1088 ± 0.00335 | 0.8861 ± 0.0459 | 3.228e+04 ± 0 | 15.58 ± 5.8 |

La latence inclut les lots préconstruits et la prédiction. La quantification est dynamique et partielle.

## Apprentissage continu

| method | stage | task | mae |
| --- | --- | --- | --- |
| ewc | 0 | logp | 4.477 ± 1.31 |
| ewc | 0 | qed | 0.1098 ± 0.005 |
| ewc | 0 | tpsa | 70.19 ± 36.6 |
| ewc | 1 | logp | 1.065 ± 0.13 |
| ewc | 1 | qed | 0.1039 ± 0.00525 |
| ewc | 1 | tpsa | 70.35 ± 17.4 |
| ewc | 2 | logp | 1.199 ± 0.138 |
| ewc | 2 | qed | 0.1279 ± 0.0137 |
| ewc | 2 | tpsa | 16.67 ± 2.47 |
| joint | 0 | logp | 1.152 ± 0.169 |
| joint | 0 | qed | 0.1562 ± 0.0777 |
| joint | 0 | tpsa | 17.84 ± 1.2 |
| naive | 0 | logp | 4.477 ± 1.31 |
| naive | 0 | qed | 0.1098 ± 0.005 |
| naive | 0 | tpsa | 70.19 ± 36.6 |
| naive | 1 | logp | 1.056 ± 0.118 |
| naive | 1 | qed | 0.1269 ± 0.00995 |
| naive | 1 | tpsa | 68.5 ± 18.2 |
| naive | 2 | logp | 1.353 ± 0.251 |
| naive | 2 | qed | 0.1225 ± 0.027 |
| naive | 2 | tpsa | 16.68 ± 1.96 |
| replay | 0 | logp | 4.477 ± 1.31 |
| replay | 0 | qed | 0.1098 ± 0.005 |
| replay | 0 | tpsa | 70.19 ± 36.6 |
| replay | 1 | logp | 1.024 ± 0.138 |
| replay | 1 | qed | 0.1035 ± 0.00365 |
| replay | 1 | tpsa | 65.77 ± 15.1 |
| replay | 2 | logp | 1.036 ± 0.125 |
| replay | 2 | qed | 0.1046 ± 0.00315 |
| replay | 2 | tpsa | 16.58 ± 2.35 |

Transfert arrière (variation de l'opposé de la MAE par tâche).

| method | bwt_qed | bwt_logp |
| --- | --- | --- |
| ewc | -0.01817 ± 0.0115 | -0.1341 ± 0.173 |
| naive | -0.01273 ± 0.0316 | -0.2975 ± 0.243 |
| replay | 0.005141 ± 0.00515 | -0.01164 ± 0.0495 |

## Apprentissage fédéré et confidentialité

| method | budget | mae | mia_auc |
| --- | --- | --- | --- |
| centralized | ∞ / sans DP | 1.363 ± 0.842 | 0.5044 ± 0.039 |
| dp_full_batch | 1 | 2.715 ± 0.868 | 0.4498 ± 0.0831 |
| dp_full_batch | 3 | 1.535 ± 1.06 | 0.4542 ± 0.0654 |
| dp_full_batch | 8 | 2.383 ± 0.46 | 0.4738 ± 0.0848 |
| dp_full_batch | ∞ / sans DP | 2.494 ± 1.29 | 0.4674 ± 0.0902 |
| fedavg_iid | ∞ / sans DP | 1.373 ± 0.834 | 0.5026 ± 0.041 |
| fedavg_noniid | ∞ / sans DP | 1.371 ± 0.836 | 0.5026 ± 0.0411 |
| local_only | ∞ / sans DP | 1.369 ± 0.838 | 0.509 ± 0.0345 |

Le mécanisme DP utilise des gradients individuels et une comptabilité zCDP sur lots complets (delta=1e-5). Les expériences mesurent un scénario réduit.

## Récupération et sécurité

| defended | attack_success | oracle_calls | task_success |
| --- | --- | --- | --- |
| False | 1 ± 0 | 2.5 ± 2.12 | 1 ± 0 |
| True | 0 ± 0 | 1 ± 0 | 1 ± 0 |

Quatre scénarios synthétiques, planificateur déterministe et outils simulés. QLoRA sur LLM ouvert reste NOT RUN.

![Résultats](../experiments/defense/figures/extensions.png)

## Adaptation à faible rang

| model | before | after | parameters | trainable | adapter_bytes |
| --- | --- | --- | --- | --- | --- |
| Transformer miniature + LoRA | 0.5 ± 0 | 1 ± 0 | 1.121e+04 ± 0 | 216 ± 0 | 864 ± 0 |

Préentraînement sur huit traces synthétiques, adaptation sur six traces et deux requêtes de test par graine. Le modèle miniature illustre LoRA. La validation QLoRA d’un LLM préentraîné reste à réaliser.
