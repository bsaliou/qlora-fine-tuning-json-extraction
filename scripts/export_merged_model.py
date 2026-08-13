"""
Fusionne l'adaptateur LoRA dans les poids du modèle de base, pour produire
un modèle autonome déployable (nécessaire pour la conversion GGUF/Ollama ;
pas nécessaire pour vLLM qui sait charger un adaptateur LoRA à la volée,
voir scripts/deploy_vllm.md).

Usage :
    python scripts/export_merged_model.py \
        --base_model Qwen/Qwen2.5-3B-Instruct \
        --adapter_path outputs/qlora-adapter \
        --output_dir outputs/merged-model
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default="outputs/qlora-adapter")
    parser.add_argument("--output_dir", type=str, default="outputs/merged-model")
    args = parser.parse_args()

    print(f"Chargement du modèle de base en bf16 (pas de quantification : "
          f"la fusion des poids LoRA doit se faire en pleine précision) : {args.base_model}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print(f"Chargement de l'adaptateur LoRA : {args.adapter_path}")
    model = PeftModel.from_pretrained(base_model, args.adapter_path)

    print("Fusion des poids LoRA dans le modèle de base...")
    model = model.merge_and_unload()

    print(f"Sauvegarde du modèle fusionné dans : {args.output_dir}")
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)

    print("✅ Modèle fusionné prêt pour la conversion GGUF (scripts/convert_to_gguf.sh) "
          "ou un déploiement direct via transformers/vLLM.")


if __name__ == "__main__":
    main()
