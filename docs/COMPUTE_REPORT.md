# Rapport de coût compute

> **À remplir après un run réel** avec les valeurs produites automatiquement
> dans `outputs/qlora-adapter/compute_report.json` par `src/train_qlora.py`.
> Les valeurs ci-dessous sont des exemples de format, pas des mesures.

## Setup

| | |
|---|---|
| Modèle de base | Qwen2.5-3B-Instruct |
| Méthode | QLoRA (4-bit NF4, r=16, alpha=32) |
| GPU | _(ex: 1x RTX 4090 24GB, ou 1x A10G sur cloud)_ |
| Provider | _(local / RunPod / Lambda Labs / Vast.ai / Google Colab Pro)_ |
| Coût horaire GPU | _(ex: $0.44/h sur RunPod A10G community cloud)_ |

## Dataset

| | |
|---|---|
| Exemples d'entraînement | 12 (échantillon démo — voir note ci-dessous) |
| Exemples d'évaluation | 6 |
| Longueur moyenne d'un exemple | ~180 tokens (ticket + JSON cible) |

> ⚠️ Le dataset fourni dans ce repo (12 exemples train / 6 eval) est un
> **échantillon démonstratif** pour que le pipeline soit exécutable et
> lisible de bout en bout. Un fine-tuning produisant un gain net et stable
> nécessite en pratique 200-500 exemples annotés minimum pour ce type de
> tâche (voir `docs/DESIGN_CHOICES.md` §1). Les métriques mesurées sur un
> dataset de 12 exemples ne sont pas représentatives d'un vrai run —
> seul le pipeline (code, format, méthodologie d'évaluation) est à juger ici.

## Mesures du run

| Métrique | Valeur |
|---|---|
| Temps d'entraînement total | _(ex: 8 min pour 3 epochs sur 12 exemples)_ |
| VRAM pic utilisée | _(ex: 9.2 GB)_ |
| Paramètres entraînables (LoRA) | _(sortie de `model.print_trainable_parameters()`, ex: ~0.6% des poids totaux)_ |
| Coût total du run | _(temps × coût horaire GPU)_ |
| Taille de l'adaptateur LoRA sauvegardé | _(ex: ~45 MB, contre ~6GB pour le modèle complet)_ |

## Comparaison à l'échelle

Pour donner un ordre de grandeur en production (dataset de 300 exemples,
3 epochs, mêmes hyperparamètres) :

| | Full fine-tuning | QLoRA (ce projet) |
|---|---|---|
| VRAM nécessaire (modèle 3B) | ~48GB+ (poids fp32 + optimiseur Adam) | ~10-12GB (4-bit + adaptateurs) |
| GPU accessible | A100 80GB ou multi-GPU | une seule RTX 4090 / A10 24GB |
| Taille du checkpoint sauvegardé | ~6GB (poids complets) | ~50-100MB (adaptateur seul) |
| Temps estimé (300 ex., 3 epochs) | _(à mesurer)_ | _(à mesurer, ordre de grandeur : 20-40 min sur GPU 24GB)_ |

## Conclusion

_(à rédiger après le run réel — ex: "Le fine-tuning QLoRA a coûté $X pour Y
minutes de calcul, contre un coût de calibration de prompt few-shot
négligeable mais un surcoût permanent de Z tokens par requête en
production — le point de rentabilité est atteint après environ N requêtes
si le modèle est servi à grande échelle.")_
