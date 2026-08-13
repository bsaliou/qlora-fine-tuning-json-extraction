# QLoRA Structured Extraction — fine-tuning d'un LLM pour l'extraction JSON de tickets support

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bsaliou/qlora-fine-tuning-json-extraction/blob/main/notebooks/qlora_colab.ipynb)

Fine-tuning QLoRA de Qwen2.5-3B-Instruct sur une tâche d'extraction
structurée (tickets de support client e-commerce → JSON), avec comparaison
quantifiée avant/après, rapport de coût compute, et déploiement via
Ollama et vLLM.

📄 **[Pourquoi ces choix techniques ?](docs/DESIGN_CHOICES.md)** — justification
de chaque décision (pourquoi QLoRA, pourquoi ces hyperparamètres, pourquoi
cette tâche, pourquoi ce modèle de base).

📊 **[Rapport de coût compute](docs/COMPUTE_REPORT.md)** — template à remplir
avec les mesures réelles d'un run (temps, VRAM, coût).

## Ce que fait ce projet

```mermaid
flowchart TD
    A[data/train.jsonl] --> B[Quantification 4-bit NF4]
    B --> C[Adaptateurs LoRA r=16 alpha=32]
    C --> D[SFTTrainer entrainement]
    D --> E[Adaptateur LoRA sauvegarde]

    E --> F[Evaluation comparative]
    G[Modele de base + few-shot] --> F
    F --> H[Rapport avant/apres]

    E --> I[Fusion des poids]
    I --> J[Conversion GGUF]
    J --> K[Ollama deploiement local]

    E --> L[vLLM LoRA hot-swap]
    L --> M[Serveur production]
```

## Le problème traité

Extraire automatiquement d'un ticket de support en langage libre une
structure JSON exploitable par un système de routing/priorisation :
catégorie, priorité, sentiment, action demandée, entités (numéro de
commande, montant, etc.) — selon le schéma défini dans
[`data/schema.json`](data/schema.json).

```json
{
  "category": "livraison",
  "priority": "haute",
  "sentiment": "tres_negatif",
  "requested_action": "remboursement_total",
  "order_id": "FR38291",
  "product_mentioned": "baskets",
  "entities": [{"type": "numero_commande", "value": "FR38291"}]
}
```

## Pourquoi le fine-tuning bat le prompting ici

| | Modèle de base + few-shot | Modèle fine-tuné (QLoRA) + zero-shot |
|---|---|---|
| Format JSON respecté à coup sûr | Non garanti | Appris directement dans les poids |
| Tokens de prompt par requête | Élevé (exemples inclus à chaque appel) | Minimal (pas d'exemples nécessaires) |
| Latence | Plus élevée (prompt plus long) | Réduite |
| Coût à l'échelle (API payante ou GPU self-hosted) | Proportionnel aux tokens d'exemples, répété à chaque appel | Coût d'entraînement one-shot, puis marginal |

Voir [`docs/DESIGN_CHOICES.md` §4](docs/DESIGN_CHOICES.md) pour le détail
de cette comparaison et sa méthodologie.

## Stack

| Composant | Choix |
|---|---|
| Modèle de base | `Qwen/Qwen2.5-3B-Instruct` (Apache 2.0) |
| Méthode | QLoRA — 4-bit NF4, r=16, alpha=32, PEFT + bitsandbytes |
| Framework d'entraînement | `trl.SFTTrainer` |
| Évaluation | Framework maison : json validity, schema compliance, field accuracy, entity F1, tokens, latence |
| Déploiement | GGUF/Ollama (edge, simple) ou vLLM + LoRA hot-swap (serveur, fort débit) |

## ⚠️ Prérequis matériel

Ce projet nécessite un **GPU CUDA** (16-24GB VRAM recommandés pour un
confort d'entraînement) pour l'entraînement et l'évaluation réelle. Aucune
partie de ce pipeline n'a été exécutée sur un GPU réel au moment de la
rédaction de ce repo — le code est complet et testé syntaxiquement, mais
les métriques dans `results/comparison_report.TEMPLATE.json` sont des
valeurs indicatives de format, explicitement marquées comme telles. Lance
un run complet avant de citer des chiffres en entretien (voir
[Reproduire les résultats](#reproduire-les-résultats) ci-dessous).

Options sans GPU local, par ordre de simplicité :
1. **[Ouvrir dans Colab](https://colab.research.google.com/github/bsaliou/qlora-fine-tuning-json-extraction/blob/main/notebooks/qlora_colab.ipynb)** (badge en haut du README) — gratuit, T4 16GB, zéro installation, le notebook fait tout (clone, dépendances, entraînement, évaluation).
2. RunPod / Lambda Labs / Vast.ai — un run complet sur ce dataset démo coûte de l'ordre de quelques dizaines de centimes à quelques dollars.
3. Docker + GPU local (voir [Démarrage rapide (Docker)](#démarrage-rapide-docker) ci-dessous) si tu as déjà une carte NVIDIA.

## Démarrage rapide (Docker)

```bash
git clone https://github.com/bsaliou/qlora-fine-tuning-json-extraction.git
cd qlora-fine-tuning-json-extraction
docker compose up          # valide le dataset (fonctionne sans GPU)
```

⚠️ `docker compose up` seul ne fait **que valider le dataset** (rapide, ne
nécessite pas de GPU) — c'est un smoke test, pas un run d'entraînement.
Docker ne résout pas le besoin de GPU : si tu n'as pas de carte NVIDIA en
local, utilise plutôt le **[notebook Colab](#️-prérequis-matériel)**
ci-dessus, nettement plus simple. Avec un GPU NVIDIA local et
[nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installé, l'entraînement/l'évaluation se lancent explicitement :

```bash
docker compose run --rm qlora python src/train_qlora.py
docker compose run --rm -e ANTHROPIC_API_KEY=sk-ant-... qlora \
    python src/evaluate.py --adapter_path outputs/qlora-adapter
```

## Installation manuelle (sans Docker)

```bash
git clone https://github.com/bsaliou/qlora-fine-tuning-json-extraction.git
cd qlora-fine-tuning-json-extraction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# éditer .env si besoin (modèle de base, tracking wandb)
```

## Reproduire les résultats

### 1. Valider le dataset

```bash
python src/dataset.py --validate data/train.jsonl
python src/dataset.py --stats data/train.jsonl
```

### 2. Lancer le fine-tuning QLoRA

```bash
python src/train_qlora.py \
    --train_path data/train.jsonl \
    --eval_path data/eval.jsonl \
    --output_dir outputs/qlora-adapter
```

Produit l'adaptateur LoRA dans `outputs/qlora-adapter/` et un
`compute_report.json` avec le temps d'entraînement et la VRAM pic mesurée
— à reporter dans `docs/COMPUTE_REPORT.md`.

### 3. Évaluer avant/après

```bash
python src/evaluate.py \
    --base_model Qwen/Qwen2.5-3B-Instruct \
    --adapter_path outputs/qlora-adapter \
    --eval_path data/eval.jsonl \
    --output results/comparison_report.json
```

Compare le modèle de base (few-shot) et le modèle fine-tuné (zero-shot) sur
le eval set, avec toutes les métriques listées ci-dessus, côte à côte.

### 4. Lancer les tests (ne nécessitent pas de GPU)

```bash
pytest tests/ -v
```

## Déploiement

**Option A — Ollama (local, simple)** :
```bash
python scripts/export_merged_model.py --output_dir outputs/merged-model
./scripts/convert_to_gguf.sh outputs/merged-model outputs/gguf
ollama create support-extractor -f scripts/Modelfile
ollama run support-extractor "Ma commande FR12345 n'est jamais arrivée."
```

**Option B — vLLM (serveur, fort débit, LoRA hot-swap sans fusion)** :
voir [`scripts/deploy_vllm.md`](scripts/deploy_vllm.md).

## Structure du repo

```
qlora-fine-tuning-json-extraction/
├── notebooks/
│   └── qlora_colab.ipynb        # notebook Colab clé en main (badge en haut du README)
├── configs/
│   ├── qlora_config.yaml       # quantification 4-bit + hyperparamètres LoRA
│   └── training_args.yaml      # arguments d'entraînement (batch, LR, epochs)
├── data/
│   ├── schema.json              # schéma JSON cible de l'extraction
│   ├── train.jsonl              # dataset d'entraînement (échantillon démo, 12 ex.)
│   └── eval.jsonl               # dataset d'évaluation (6 ex., non vus à l'entraînement)
├── src/
│   ├── dataset.py                # validation + stats du dataset
│   ├── train_qlora.py            # script d'entraînement QLoRA
│   ├── inference.py              # inférence base (few-shot) vs fine-tuné (zero-shot)
│   ├── metrics.py                # métriques d'évaluation (validity, schema, F1, tokens)
│   └── evaluate.py               # script de comparaison avant/après
├── scripts/
│   ├── export_merged_model.py    # fusion LoRA -> modèle autonome
│   ├── convert_to_gguf.sh        # conversion GGUF pour Ollama
│   ├── Modelfile                 # config Ollama
│   └── deploy_vllm.md            # guide de déploiement vLLM
├── docs/
│   ├── DESIGN_CHOICES.md         # justification de chaque choix technique
│   └── COMPUTE_REPORT.md         # template de rapport de coût/temps
├── results/
│   └── comparison_report.TEMPLATE.json  # format attendu, valeurs indicatives
└── tests/                         # tests unitaires (métriques, dataset — sans GPU)
```

## Limites connues

- Dataset démo volontairement petit (12/6 exemples) pour rester exécutable
  rapidement — voir `docs/DESIGN_CHOICES.md` §5 pour la taille recommandée
  en production (200-500 exemples).
- Aucun run réel n'a été effectué sur GPU au moment de la rédaction ; les
  métriques du template sont indicatives, pas mesurées.
- `SFTTrainer` charge tout le dataset en mémoire — pour un dataset de
  production plus large, prévoir un dataset en streaming.

## Licence

MIT — voir [LICENSE](LICENSE).
