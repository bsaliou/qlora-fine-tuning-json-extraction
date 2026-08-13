"""
Tests des métriques — aucun n'a besoin d'un GPU ou d'un modèle chargé,
ce qui permet de les faire tourner en CI classique.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import aggregate_results, evaluate_example, parse_or_none  # noqa: E402

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "data" / "schema.json"

with open(SCHEMA_PATH, encoding="utf-8") as f:
    SCHEMA = json.load(f)

GROUND_TRUTH = {
    "category": "livraison",
    "priority": "haute",
    "sentiment": "negatif",
    "requested_action": "remboursement_total",
    "order_id": "FR12345",
    "product_mentioned": "baskets",
    "entities": [{"type": "numero_commande", "value": "FR12345"}],
}


def test_parse_or_none_handles_markdown_fences():
    raw = '```json\n{"category": "livraison"}\n```'
    parsed = parse_or_none(raw)
    assert parsed == {"category": "livraison"}


def test_parse_or_none_returns_none_on_garbage():
    assert parse_or_none("ceci n'est pas du json") is None


def test_evaluate_example_perfect_match():
    raw_output = json.dumps(GROUND_TRUTH)
    result = evaluate_example(raw_output, GROUND_TRUTH, SCHEMA)
    assert result.is_valid_json
    assert result.is_schema_compliant
    assert all(result.field_matches.values())
    assert result.entity_f1 == 1.0


def test_evaluate_example_invalid_json():
    result = evaluate_example("pas du json du tout", GROUND_TRUTH, SCHEMA)
    assert not result.is_valid_json
    assert not result.is_schema_compliant
    assert result.entity_f1 == 0.0


def test_evaluate_example_wrong_enum_value_fails_schema():
    bad = {**GROUND_TRUTH, "category": "categorie_inexistante"}
    result = evaluate_example(json.dumps(bad), GROUND_TRUTH, SCHEMA)
    assert result.is_valid_json
    assert not result.is_schema_compliant  # valeur hors enum


def test_evaluate_example_partial_field_match():
    partial = {**GROUND_TRUTH, "priority": "basse"}  # erreur volontaire
    result = evaluate_example(json.dumps(partial), GROUND_TRUTH, SCHEMA)
    assert result.field_matches["priority"] is False
    assert result.field_matches["category"] is True


def test_aggregate_results_empty_list():
    assert aggregate_results([]) == {}


def test_aggregate_results_averages_correctly():
    r1 = evaluate_example(json.dumps(GROUND_TRUTH), GROUND_TRUTH, SCHEMA)
    r2 = evaluate_example("invalide", GROUND_TRUTH, SCHEMA)
    agg = aggregate_results([r1, r2])
    assert agg["n_examples"] == 2
    assert agg["json_validity_rate"] == 0.5
