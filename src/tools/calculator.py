"""
Outil calculatrice. Volontairement séparé du LLM : un LLM fait des erreurs
d'arithmétique sur des calculs un peu longs, un vrai évaluateur non.

Sécurité : PAS d'`eval()` brut sur une chaîne générée par un LLM (donc
potentiellement influencée par une entrée utilisateur adverse) — on parse
l'expression en AST et on n'autorise qu'un sous-ensemble d'opérations
arithmétiques, en rejetant explicitement tout appel de fonction, import,
ou accès attribut.
"""
from __future__ import annotations

import ast
import operator

from src.tools.base import PermanentToolError, Tool

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise PermanentToolError(
        f"Expression non autorisée dans la calculatrice : {ast.dump(node)}"
    )


class CalculatorTool(Tool):
    name = "calculator"
    description = (
        "Évalue une expression arithmétique (+, -, *, /, %, **). "
        "À utiliser pour tout calcul numérique plutôt que de calculer mentalement."
    )

    def spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Expression arithmétique, ex: (89.90 + 24.90) * 2",
                    }
                },
                "required": ["expression"],
            },
        }

    def _run(self, expression: str) -> float:
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as e:
            raise PermanentToolError(f"Expression invalide : {e}") from e
        return _safe_eval(tree.body)
