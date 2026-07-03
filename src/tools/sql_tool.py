"""
Outil SQL : génère une requête à partir d'une question en langage naturel,
la valide (SELECT-only — jamais d'écriture), l'exécute, et fournit un
mécanisme de correction en boucle si la requête échoue (l'erreur SQL est
renvoyée au LLM pour qu'il corrige, jusqu'à `max_retries` fois).

Le "tool" au sens de l'agent est `SQLQueryTool.run()` — mais contrairement
aux autres outils du projet, celui-ci a une logique de retry *sémantique*
(corriger la requête) en plus du retry *mécanique* hérité de `Tool.run()`
(relancer un appel réseau identique). Voir docs/DESIGN_CHOICES.md §2 pour
la distinction entre ces deux niveaux.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import sqlparse

from src.config import CONFIG
from src.llm.client import LLMClient
from src.tools.base import PermanentToolError, Tool, TransientToolError

FORBIDDEN_KEYWORDS = {
    "insert", "update", "delete", "drop", "alter", "create",
    "truncate", "replace", "attach", "detach", "pragma",
}

SCHEMA_DESCRIPTION = """
Tables disponibles :

customers(customer_id, name, email, country, signup_date)
products(product_id, name, category, unit_price)
orders(order_id, customer_id, order_date, status)   -- status: 'livree' | 'en_cours' | 'annulee'
order_items(order_item_id, order_id, product_id, quantity)
"""


@dataclass
class SQLExecutionResult:
    question: str
    sql_query: str
    columns: list[str]
    rows: list[tuple]
    n_attempts: int
    is_plausible: bool
    plausibility_note: str


class SQLValidationError(PermanentToolError):
    pass


def validate_select_only(query: str) -> None:
    """
    Garde-fou de sécurité : rejette toute requête qui n'est pas un SELECT
    pur. C'est une vérification statique (regex + sqlparse), pas une
    confiance aveugle dans le prompt système — le LLM peut halluciner un
    DROP TABLE, le code ne doit jamais l'exécuter.
    """
    parsed = sqlparse.parse(query)
    if len(parsed) != 1:
        raise SQLValidationError("Une seule requête SQL est autorisée par appel (pas de chaînage ';').")

    stmt = parsed[0]
    stmt_type = stmt.get_type()
    if stmt_type != "SELECT":
        raise SQLValidationError(f"Seules les requêtes SELECT sont autorisées (reçu : {stmt_type}).")

    lowered = query.lower()
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", lowered):
            raise SQLValidationError(f"Mot-clé interdit détecté dans la requête : '{kw}'.")


class SQLQueryTool(Tool):
    name = "query_database"
    description = (
        "Répond à une question en générant et exécutant une requête SQL SELECT "
        "sur la base clients/commandes/produits. À utiliser pour toute question "
        "portant sur des données précises (montants, comptages, dates, clients)."
    )

    def __init__(self, db_path: str | None = None, llm_client: LLMClient | None = None):
        self.db_path = db_path or CONFIG.database.sqlite_path
        self.llm = llm_client or LLMClient()

    def spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "La question en langage naturel à traduire en SQL",
                    }
                },
                "required": ["question"],
            },
        }

    def _generate_sql(self, question: str, previous_error: str | None = None) -> str:
        prompt = f"""Tu es un générateur de requêtes SQLite. Voici le schéma disponible :

{SCHEMA_DESCRIPTION}

Question : {question}

Génère UNE SEULE requête SQL SELECT qui répond à cette question.
Réponds uniquement avec la requête SQL, sans explication, sans balises markdown."""

        if previous_error:
            prompt += f"""

Ta requête précédente a échoué avec cette erreur : {previous_error}
Corrige la requête en conséquence."""

        raw = self.llm.complete(prompt, max_tokens=300)
        return _clean_sql(raw)

    def _execute(self, query: str) -> tuple[list[str], list[tuple]]:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(query)
            columns = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            conn.close()
            return columns, rows
        except sqlite3.OperationalError as e:
            # erreur de syntaxe / colonne inexistante -> corrigible par le LLM, donc "transitoire"
            # au sens agent (on va reformuler et réessayer), même si ce n'est pas réseau
            raise TransientToolError(f"Erreur SQLite : {e}") from e

    def _check_plausibility(self, question: str, result: SQLExecutionResult) -> tuple[bool, str]:
        """
        Deuxième passe LLM : le résultat brut (souvent une liste de tuples)
        répond-il plausiblement à la question posée ? Détecte les cas où la
        requête s'exécute sans erreur SQL mais ne répond pas à la bonne
        question (mauvais filtre, mauvaise agrégation).
        """
        preview = result.rows[:5]
        prompt = f"""Question posée : {question}
Requête SQL exécutée : {result.sql_query}
Colonnes retournées : {result.columns}
Aperçu des résultats (5 premières lignes) : {preview}
Nombre total de lignes : {len(result.rows)}

Ce résultat répond-il plausiblement à la question posée ? Réponds au format :
PLAUSIBLE: oui/non
NOTE: une phrase d'explication courte"""

        raw = self.llm.complete(prompt, max_tokens=150)
        is_plausible = "oui" in raw.lower().split("note:")[0]
        note = raw.split("NOTE:")[-1].strip() if "NOTE:" in raw else raw.strip()
        return is_plausible, note

    def _run(self, question: str) -> SQLExecutionResult:
        max_attempts = CONFIG.agent_loop.max_tool_retries + 1
        last_error: str | None = None
        query = ""

        for attempt in range(1, max_attempts + 1):
            query = self._generate_sql(question, previous_error=last_error)
            try:
                validate_select_only(query)
            except SQLValidationError as e:
                last_error = str(e)
                if attempt == max_attempts:
                    raise
                continue

            try:
                columns, rows = self._execute(query)
                result = SQLExecutionResult(
                    question=question, sql_query=query, columns=columns, rows=rows,
                    n_attempts=attempt, is_plausible=True, plausibility_note="",
                )
                is_plausible, note = self._check_plausibility(question, result)
                result.is_plausible = is_plausible
                result.plausibility_note = note
                return result
            except TransientToolError as e:
                last_error = str(e)
                if attempt == max_attempts:
                    raise

        raise PermanentToolError(f"Échec après {max_attempts} tentatives. Dernière erreur : {last_error}")


def _clean_sql(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[3:] if text[:3].lower() == "sql" else text
    return text.strip().rstrip(";").strip() + ";"
