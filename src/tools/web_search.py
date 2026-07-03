"""
Outil de recherche web — connecte l'agent à une vraie API externe.

Deux providers :
  - DuckDuckGo (gratuit, sans clé) : provider par défaut
  - Tavily (payant, nécessite une clé) : meilleure qualité pour un agent
    (résultats déjà nettoyés/résumés, pensé pour du RAG/agentic use case)

Démonstration concrète du fallback outil : si le provider configuré échoue
(rate limit, timeout, erreur réseau), l'outil bascule automatiquement sur
l'autre provider plutôt que de faire échouer tout le tour de l'agent.
"""
from __future__ import annotations

from dataclasses import dataclass

import requests

from src.config import CONFIG
from src.tools.base import Tool, TransientToolError


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Recherche des informations récentes ou externes sur le web. "
        "À utiliser pour tout ce qui n'est pas dans la base de données interne "
        "(actualité, informations générales, vérification de faits récents)."
    )

    def __init__(self, cfg=CONFIG.web_search):
        self.cfg = cfg

    def spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "La requête de recherche"}
                },
                "required": ["query"],
            },
        }

    def _run(self, query: str) -> list[SearchHit]:
        if self.cfg.provider == "tavily":
            return self._search_tavily(query)
        return self._search_duckduckgo(query)

    def fallback(self, error: Exception, **kwargs) -> list[SearchHit] | None:
        query = kwargs.get("query", "")
        # bascule vers l'autre provider si le provider principal a échoué
        try:
            if self.cfg.provider == "tavily":
                return self._search_duckduckgo(query)
            elif self.cfg.tavily_api_key:
                return self._search_tavily(query)
        except Exception:
            pass
        return None

    def _search_duckduckgo(self, query: str) -> list[SearchHit]:
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=self.cfg.max_results))
            return [
                SearchHit(title=r.get("title", ""), url=r.get("href", ""), snippet=r.get("body", ""))
                for r in results
            ]
        except Exception as e:
            raise TransientToolError(f"Échec de la recherche DuckDuckGo : {e}") from e

    def _search_tavily(self, query: str) -> list[SearchHit]:
        if not self.cfg.tavily_api_key:
            raise TransientToolError("TAVILY_API_KEY non configurée.")
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.cfg.tavily_api_key,
                    "query": query,
                    "max_results": self.cfg.max_results,
                },
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                SearchHit(title=r.get("title", ""), url=r.get("url", ""), snippet=r.get("content", ""))
                for r in data.get("results", [])
            ]
        except requests.RequestException as e:
            raise TransientToolError(f"Échec de la recherche Tavily : {e}") from e
