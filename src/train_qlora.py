"""
Fine-tuning QLoRA d'un modèle causal (Qwen2.5-3B-Instruct par défaut) sur la
tâche d'extraction structurée de tickets de support.

Ce script est écrit pour tourner sur un GPU CUDA (24GB recommandé pour un
modèle 3B en confort ; possible en dessous en réduisant le batch size et en
augmentant gradient_accumulation_steps). Il ne peut pas s'exécuter sans GPU
— voir docs/COMPUTE_REPORT.md pour les mesures réelles à consigner après un
run, et docs/DESIGN_CHOICES.md pour la justification de chaque hyperparamètre.

Usage :
    python src/train_qlora.py \
        --train_path data/train.jsonl \
        --eval_path data/eval.jsonl \
        --output_dir outputs/qlora-adapter
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_quantization_config(qcfg: dict) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=qcfg["load_in_4bit"],
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=qcfg["bnb_4bit_use_double_quant"],
    )


def build_lora_config(lcfg: dict) -> LoraConfig:
    return LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg["lora_dropout"],
        bias=lcfg["bias"],
        target_modules=lcfg["target_modules"],
        task_type=lcfg["task_type"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default=os.getenv("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    parser.add_argument("--train_path", type=str, default="data/train.jsonl")
    parser.add_argument("--eval_path", type=str, default="data/eval.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/qlora-adapter")
    args = parser.parse_args()

    qlora_cfg = load_yaml("qlora_config.yaml")
    train_cfg = load_yaml("training_args.yaml")["training"]

    print(f"Chargement du tokenizer et du modèle de base : {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = build_quantization_config(qlora_cfg["quantization"])
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = build_lora_config(qlora_cfg["lora"])
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # sortie utile à consigner dans le rapport de coût

    train_dataset = load_dataset("json", data_files=args.train_path, split="train")
    eval_dataset = load_dataset("json", data_files=args.eval_path, split="train")

    def format_example(example: dict) -> dict:
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}

    train_dataset = train_dataset.map(format_example, remove_columns=train_dataset.column_names)
    eval_dataset = eval_dataset.map(format_example, remove_columns=eval_dataset.column_names)

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        max_grad_norm=train_cfg["max_grad_norm"],
        optim=train_cfg["optim"],
        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        save_strategy=train_cfg["save_strategy"],
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        metric_for_best_model=train_cfg["metric_for_best_model"],
        bf16=train_cfg["bf16"],
        max_seq_length=train_cfg["max_seq_length"],
        packing=train_cfg["packing"],
        seed=train_cfg["seed"],
        dataset_text_field="text",
        report_to="wandb" if os.getenv("USE_WANDB", "false").lower() == "true" else "none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    # --- mesure du coût compute, pour docs/COMPUTE_REPORT.md ---
    start_time = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer.train()

    elapsed_seconds = time.time() - start_time
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    )

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    compute_report = {
        "base_model": args.base_model,
        "training_time_seconds": round(elapsed_seconds, 1),
        "training_time_human": f"{elapsed_seconds / 60:.1f} min",
        "peak_vram_gb": round(peak_vram_gb, 2) if peak_vram_gb else None,
        "n_train_examples": len(train_dataset),
        "n_epochs": train_cfg["num_train_epochs"],
        "effective_batch_size": (
            train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"]
        ),
    }
    report_path = Path(args.output_dir) / "compute_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(compute_report, f, indent=2, ensure_ascii=False)

    print("\n=== Rapport de coût compute ===")
    print(json.dumps(compute_report, indent=2, ensure_ascii=False))
    print(f"\nAdaptateur LoRA sauvegardé dans : {args.output_dir}")


if __name__ == "__main__":
    main()
