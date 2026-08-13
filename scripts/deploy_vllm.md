# Déploiement via vLLM (LoRA hot-swap, sans fusion des poids)

vLLM peut charger un adaptateur LoRA **par-dessus le modèle de base à la
volée**, sans avoir besoin de fusionner les poids au préalable
(contrairement au chemin GGUF/Ollama). C'est l'option recommandée pour un
déploiement serveur à fort débit, car :

- le modèle de base reste partagé en mémoire, seul l'adaptateur LoRA (quelques
  dizaines de Mo) est spécifique — on peut même servir plusieurs adaptateurs
  différents (plusieurs tâches / clients) sur le même modèle de base chargé
  une seule fois ;
- vLLM apporte le paged attention et le continuous batching, donc un débit
  bien supérieur à `transformers.generate()` utilisé dans `src/inference.py`
  (qui n'est adapté qu'à l'évaluation offline, pas à la production).

## 1. Installation

```bash
pip install vllm==0.5.0   # nécessite CUDA
```

## 2. Lancer le serveur avec l'adaptateur LoRA

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-3B-Instruct \
    --enable-lora \
    --lora-modules support-extractor=outputs/qlora-adapter \
    --max-model-len 2048 \
    --dtype bfloat16
```

Le serveur expose une API compatible OpenAI sur `http://localhost:8000/v1`.

## 3. Appeler le modèle fine-tuné

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="support-extractor",  # nom donné au --lora-modules
    messages=[
        {"role": "system", "content": "Tu extrais les informations d'un ticket de support client au format JSON strict, selon le schéma fourni. Ne réponds que par le JSON, sans texte autour."},
        {"role": "user", "content": "Ma commande FR12345 n'est jamais arrivée, je veux un remboursement."},
    ],
    temperature=0.0,
)
print(response.choices[0].message.content)
```

## 4. Servir plusieurs adaptateurs en parallèle (optionnel)

```bash
--lora-modules support-extractor=outputs/qlora-adapter \
                autre-tache=outputs/autre-adapter
```

Chaque requête choisit l'adaptateur via le champ `model` — utile si ce même
pipeline QLoRA sert plusieurs tâches d'extraction (support, avis produits,
etc.) sans multiplier les déploiements de modèle complet.

## Comparaison des deux chemins de déploiement

| | GGUF + Ollama | vLLM + LoRA hot-swap |
|---|---|---|
| Fusion des poids requise | Oui (`scripts/export_merged_model.py`) | Non |
| Cible | Poste local / CPU / edge | Serveur GPU, production à fort débit |
| Débit | Faible (1 requête à la fois) | Élevé (continuous batching) |
| Multi-adaptateurs sur un même modèle | Non (un GGUF = un modèle figé) | Oui |
| Simplicité de mise en route | Très simple (`ollama run`) | Nécessite un GPU dédié au serveur |
