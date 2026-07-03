"""
Registre central des outils disponibles pour l'agent. Découple la boucle
de l'agent (src/agent/core.py) de la liste concrète des outils — ajouter un
nouvel outil ne nécessite de toucher que ce fichier.
"""
from __future__ import annotations

from src.tools.base import Tool
from src.tools.calculator import CalculatorTool
from src.tools.sql_tool import SQLQueryTool
from src.tools.web_search import WebSearchTool


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {t.name: t for t in (tools or self._default_tools())}

    @staticmethod
    def _default_tools() -> list[Tool]:
        return [SQLQueryTool(), CalculatorTool(), WebSearchTool()]

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Outil inconnu : '{name}'. Outils disponibles : {list(self._tools)}")
        return self._tools[name]

    def specs(self) -> list[dict]:
        """Format attendu par l'API de tool-use d'Anthropic."""
        return [t.spec() for t in self._tools.values()]

    def __contains__(self, name: str) -> bool:
        return name in self._tools
