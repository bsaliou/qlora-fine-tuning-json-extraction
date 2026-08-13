"""
Métriques concrètes pour comparer base model vs. modèle fine-tuné sur la
tâche d'extraction structurée. Chaque métrique répond à une question précise
plutôt qu'un vague "ça marche mieux" :

- json_validity_rate    : le modèle produit-il un JSON syntaxiquement valide ?
- schema_compliance_rate: ce JSON respecte-t-il le schéma (enums, champs requis) ?
- field_accuracy        : par champ, taux de correspondance exacte avec la référence
- field_f1 (entities)   : F1 sur les entités extraites (liste non ordonnée, matching par valeur)
- avg_prompt_tokens     : coût en tokens de prompt (few-shot vs zero-shot)
- avg_latency_seconds   : latence d'inférence par exemple
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from jsonschema import Draft7Validator

SCALAR_FIELDS = ["category", "priority", "sentiment", "requested_action", "order_id", "product_mentioned"]


@dataclass
class ExampleEvalResult:
    is_valid_json: bool
    is_schema_compliant: bool
    field_matches: dict[str, bool] = field(default_factory=dict)
    entity_precision: float = 0.0
    entity_recall: float = 0.0
    entity_f1: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0


def parse_or_none(raw_output: str) -> dict | None:
    """Tolère un JSON entouré de texte parasite (```json ... ``` par ex.)."""
    text = raw_output.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[4:] if text.lower().startswith("json") else text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start: end + 1])
    except json.JSONDecodeError:
        return None


def evaluate_example(
    raw_output: str,
    ground_truth: dict,
    schema: dict,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_seconds: float = 0.0,
) -> ExampleEvalResult:
    parsed = parse_or_none(raw_output)
    is_valid_json = parsed is not None

    is_schema_compliant = False
    field_matches = {f: False for f in SCALAR_FIELDS}
    ep = er = ef1 = 0.0

    if is_valid_json:
        validator = Draft7Validator(schema)
        is_schema_compliant = len(list(validator.iter_errors(parsed))) == 0

        for f in SCALAR_FIELDS:
            field_matches[f] = parsed.get(f) == ground_truth.get(f)

        ep, er, ef1 = _entity_prf1(
            parsed.get("entities", []), ground_truth.get("entities", [])
        )

    return ExampleEvalResult(
        is_valid_json=is_valid_json,
        is_schema_compliant=is_schema_compliant,
        field_matches=field_matches,
        entity_precision=ep,
        entity_recall=er,
        entity_f1=ef1,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_seconds=latency_seconds,
    )


def _entity_prf1(predicted: list[dict], gold: list[dict]) -> tuple[float, float, float]:
    pred_set = {(e.get("type"), e.get("value")) for e in predicted}
    gold_set = {(e.get("type"), e.get("value")) for e in gold}

    if not pred_set and not gold_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gold_set:
        return 0.0, 0.0, 0.0

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def aggregate_results(results: list[ExampleEvalResult]) -> dict:
    n = len(results)
    if n == 0:
        return {}

    field_accuracy = {
        f: round(sum(r.field_matches.get(f, False) for r in results) / n, 3)
        for f in SCALAR_FIELDS
    }

    return {
        "n_examples": n,
        "json_validity_rate": round(sum(r.is_valid_json for r in results) / n, 3),
        "schema_compliance_rate": round(sum(r.is_schema_compliant for r in results) / n, 3),
        "field_accuracy": field_accuracy,
        "avg_field_accuracy": round(
            sum(field_accuracy.values()) / len(field_accuracy), 3
        ),
        "entity_f1": round(sum(r.entity_f1 for r in results) / n, 3),
        "avg_prompt_tokens": round(sum(r.prompt_tokens for r in results) / n, 1),
        "avg_completion_tokens": round(sum(r.completion_tokens for r in results) / n, 1),
        "avg_latency_seconds": round(sum(r.latency_seconds for r in results) / n, 3),
    }
