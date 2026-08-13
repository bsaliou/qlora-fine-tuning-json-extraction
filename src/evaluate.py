"""
Évalue et compare le modèle de base (few-shot) et le modèle fine-tuné
(zero-shot) sur le eval set, produit un rapport JSON avec toutes les
métriques de src/metrics.py, côte à côte.

Usage :
    python src/evaluate.py \
        --base_model Qwen/Qwen2.5-3B-Instruct \
        --adapter_path outputs/qlora-adapter \
        --eval_path data/eval.jsonl \
        --output results/comparison_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference import ExtractionModel
from src.metrics import aggregate_results, evaluate_example

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "data" / "schema.json"


def load_eval_set(path: str) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ticket = row["messages"][1]["content"]
            ground_truth = json.loads(row["messages"][2]["content"])
            examples.append({"ticket": ticket, "ground_truth": ground_truth})
    return examples


def run_eval(model: ExtractionModel, examples: list[dict], schema: dict) -> tuple[dict, list[dict]]:
    results = []
    per_example_detail = []
    for ex in examples:
        inf = model.extract(ex["ticket"])
        res = evaluate_example(
            raw_output=inf.raw_output,
            ground_truth=ex["ground_truth"],
            schema=schema,
            prompt_tokens=inf.prompt_tokens,
            completion_tokens=inf.completion_tokens,
            latency_seconds=inf.latency_seconds,
        )
        results.append(res)
        per_example_detail.append(
            {
                "ticket": ex["ticket"][:80] + "...",
                "raw_output": inf.raw_output,
                "is_valid_json": res.is_valid_json,
                "schema_compliant": res.is_schema_compliant,
            }
        )
    return aggregate_results(results), per_example_detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default="outputs/qlora-adapter")
    parser.add_argument("--eval_path", type=str, default="data/eval.jsonl")
    parser.add_argument("--output", type=str, default="results/comparison_report.json")
    args = parser.parse_args()

    with open(SCHEMA_PATH, encoding="utf-8") as f:
        schema = json.load(f)
    examples = load_eval_set(args.eval_path)

    print(f"→ Évaluation du modèle de base ({args.base_model}, few-shot)...")
    base_model = ExtractionModel(args.base_model, adapter_path=None)
    base_metrics, base_detail = run_eval(base_model, examples, schema)
    del base_model  # libère la VRAM avant de charger le modèle fine-tuné

    print(f"→ Évaluation du modèle fine-tuné ({args.adapter_path}, zero-shot)...")
    ft_model = ExtractionModel(args.base_model, adapter_path=args.adapter_path)
    ft_metrics, ft_detail = run_eval(ft_model, examples, schema)

    report = {
        "base_model": {"config": "few-shot (3 exemples)", "metrics": base_metrics},
        "fine_tuned_model": {"config": "zero-shot (QLoRA)", "metrics": ft_metrics},
        "delta": {
            "json_validity_rate": round(
                ft_metrics["json_validity_rate"] - base_metrics["json_validity_rate"], 3
            ),
            "schema_compliance_rate": round(
                ft_metrics["schema_compliance_rate"] - base_metrics["schema_compliance_rate"], 3
            ),
            "avg_field_accuracy": round(
                ft_metrics["avg_field_accuracy"] - base_metrics["avg_field_accuracy"], 3
            ),
            "entity_f1": round(ft_metrics["entity_f1"] - base_metrics["entity_f1"], 3),
            "prompt_tokens_saved": round(
                base_metrics["avg_prompt_tokens"] - ft_metrics["avg_prompt_tokens"], 1
            ),
        },
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(Path(args.output).with_suffix(".detail.json"), "w", encoding="utf-8") as f:
        json.dump({"base": base_detail, "fine_tuned": ft_detail}, f, indent=2, ensure_ascii=False)

    print("\n=== Rapport comparatif ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nRapport détaillé sauvegardé : {args.output}")


if __name__ == "__main__":
    main()
