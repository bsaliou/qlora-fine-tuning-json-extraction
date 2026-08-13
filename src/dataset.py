"""
Validation du dataset d'entraînement/évaluation contre le schéma JSON cible,
et statistiques de répartition des classes (utile pour repérer un
déséquilibre avant même de lancer un entraînement coûteux).

Le dataset fourni ici (data/train.jsonl : 12 exemples, data/eval.jsonl : 6
exemples) est un échantillon démonstratif. Pour un vrai run de fine-tuning,
voir docs/DESIGN_CHOICES.md §1 sur la taille de dataset recommandée
(200-500 exemples annotés a minima pour un gain net et stable sur un
modèle 3B) et les stratégies pour l'obtenir (annotation manuelle sur des
tickets réels anonymisés, ou génération synthétique + relecture humaine).

Usage :
    python src/dataset.py --validate data/train.jsonl
    python src/dataset.py --stats data/train.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from jsonschema import Draft7Validator

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "data" / "schema.json"


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_dataset(path: str | Path) -> dict:
    """
    Vérifie que chaque exemple :
      1. a la structure de messages attendue (system/user/assistant)
      2. contient dans le message `assistant` un JSON valide
      3. ce JSON respecte le schéma cible (data/schema.json)
    Retourne un rapport avec le nombre d'erreurs par type.
    """
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        schema = json.load(f)
    validator = Draft7Validator(schema)

    examples = load_jsonl(path)
    errors = {"structure": [], "json_parse": [], "schema": []}

    for i, ex in enumerate(examples):
        roles = [m["role"] for m in ex.get("messages", [])]
        if roles != ["system", "user", "assistant"]:
            errors["structure"].append(i)
            continue

        raw = ex["messages"][2]["content"]
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            errors["json_parse"].append(i)
            continue

        schema_errors = sorted(validator.iter_errors(parsed), key=lambda e: e.path)
        if schema_errors:
            errors["schema"].append((i, [e.message for e in schema_errors]))

    n = len(examples)
    n_valid = n - len(errors["structure"]) - len(errors["json_parse"]) - len(errors["schema"])
    return {
        "total_examples": n,
        "valid_examples": n_valid,
        "valid_rate": round(n_valid / n, 3) if n else 0.0,
        "errors": errors,
    }


def dataset_stats(path: str | Path) -> dict:
    examples = load_jsonl(path)
    categories, priorities, sentiments, actions = Counter(), Counter(), Counter(), Counter()

    for ex in examples:
        try:
            parsed = json.loads(ex["messages"][2]["content"])
        except (json.JSONDecodeError, KeyError, IndexError):
            continue
        categories[parsed.get("category")] += 1
        priorities[parsed.get("priority")] += 1
        sentiments[parsed.get("sentiment")] += 1
        actions[parsed.get("requested_action")] += 1

    return {
        "n_examples": len(examples),
        "category_distribution": dict(categories),
        "priority_distribution": dict(priorities),
        "sentiment_distribution": dict(sentiments),
        "action_distribution": dict(actions),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", type=str, help="Chemin du .jsonl à valider contre le schéma")
    parser.add_argument("--stats", type=str, help="Chemin du .jsonl pour lequel afficher des statistiques")
    args = parser.parse_args()

    if args.validate:
        report = validate_dataset(args.validate)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if report["valid_rate"] < 1.0:
            raise SystemExit(1)

    if args.stats:
        stats = dataset_stats(args.stats)
        print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
