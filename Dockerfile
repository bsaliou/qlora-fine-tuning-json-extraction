# Image CUDA : ce projet nécessite un GPU NVIDIA pour l'entraînement et
# l'évaluation réelle (voir README §Prérequis matériel). L'image de base
# fonctionne aussi sans GPU pour la validation du dataset (CPU-only).
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip git \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.11 /usr/bin/python

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Commande par défaut : validation du dataset (ne nécessite pas de GPU).
# L'entraînement/évaluation réels se lancent explicitement, voir README.
CMD ["python", "src/dataset.py", "--validate", "data/train.jsonl"]
