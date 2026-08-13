#!/usr/bin/env bash
# Convertit le modèle fusionné (outputs/merged-model) en GGUF quantifié,
# format requis par Ollama et llama.cpp.
#
# Prérequis : cloner llama.cpp et installer ses dépendances Python
#   git clone https://github.com/ggerganov/llama.cpp
#   pip install -r llama.cpp/requirements.txt
#
# Usage :
#   ./scripts/convert_to_gguf.sh outputs/merged-model outputs/gguf

set -euo pipefail

MERGED_MODEL_DIR="${1:-outputs/merged-model}"
GGUF_OUTPUT_DIR="${2:-outputs/gguf}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-./llama.cpp}"
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"   # bon compromis qualité/taille pour un déploiement local

if [ ! -d "$LLAMA_CPP_DIR" ]; then
  echo "❌ llama.cpp introuvable à '$LLAMA_CPP_DIR'."
  echo "   Clone-le d'abord : git clone https://github.com/ggerganov/llama.cpp"
  exit 1
fi

mkdir -p "$GGUF_OUTPUT_DIR"

echo "→ Conversion en GGUF (fp16, non quantifié) ..."
python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
  "$MERGED_MODEL_DIR" \
  --outfile "$GGUF_OUTPUT_DIR/model-fp16.gguf" \
  --outtype f16

echo "→ Quantification en $QUANT_TYPE ..."
"$LLAMA_CPP_DIR/llama-quantize" \
  "$GGUF_OUTPUT_DIR/model-fp16.gguf" \
  "$GGUF_OUTPUT_DIR/model-$QUANT_TYPE.gguf" \
  "$QUANT_TYPE"

echo "✅ GGUF quantifié prêt : $GGUF_OUTPUT_DIR/model-$QUANT_TYPE.gguf"
echo "   Étape suivante : ollama create -f scripts/Modelfile support-extractor"
