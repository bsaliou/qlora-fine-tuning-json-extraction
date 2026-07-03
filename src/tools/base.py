"""
Interface commune à tous les outils de l'agent, avec gestion d'erreurs
intégrée : retry avec backoff exponentiel pour les erreurs transitoires
(réseau, timeout), et mécanisme de fallback explicite si un outil échoue
après tous ses essais.

Pourquoi ce wrapper plutôt que de laisser chaque outil gérer ses erreurs
à sa façon ? Voir docs/DESIGN_CHOICES.md §3 — en résumé : centraliser la
politique de retry/fallback évite que la boucle de l'agent (src/agent/core.py)
ait besoin de connaître les détails d'échec de chaque outil individuellement.
Elle ne voit que deux issues possibles : ToolResult(success=True/False).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


class TransientToolError(Exception):
    """Erreur probablement temporaire (réseau, rate limit) — vaut la peine de retry."""


class PermanentToolError(Exception):
    """Erreur qui ne se résoudra pas en réessayant (requête SQL invalide, entrée malformée)."""


@dataclass
class ToolResult:
    success: bool
    output: Any
    error: str | None = None
    tool_name: str = ""
    attempts: int = 1
    used_fallback: bool = False


class Tool(ABC):
    name: str
    description: str  # utilisée dans le prompt système pour que le LLM sache quand l'appeler

    @abstractmethod
    def _run(self, **kwargs) -> Any:
        """Logique métier de l'outil. Lève TransientToolError ou PermanentToolError en cas d'échec."""
        ...

    def fallback(self, error: Exception, **kwargs) -> Any | None:
        """
        Surchargée par les outils qui ont une stratégie de repli (ex: le tool
        de recherche web bascule sur un second provider). Retourne None si
        aucun fallback n'est disponible pour cet outil.
        """
        return None

    def run(self, max_retries: int = 2, **kwargs) -> ToolResult:
        attempts = 0

        @retry(
            stop=stop_after_attempt(max_retries + 1),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
            retry=retry_if_exception_type(TransientToolError),
            reraise=True,
        )
        def _call():
            nonlocal attempts
            attempts += 1
            return self._run(**kwargs)

        try:
            output = _call()
            return ToolResult(success=True, output=output, tool_name=self.name, attempts=attempts)
        except PermanentToolError as e:
            # pas de retry pour une erreur permanente, mais on tente un fallback si défini
            fb = self.fallback(e, **kwargs)
            if fb is not None:
                return ToolResult(
                    success=True, output=fb, tool_name=self.name,
                    attempts=attempts, used_fallback=True,
                )
            return ToolResult(success=False, output=None, error=str(e), tool_name=self.name, attempts=attempts)
        except TransientToolError as e:
            # tous les retries ont échoué, on tente un fallback avant d'abandonner
            fb = self.fallback(e, **kwargs)
            if fb is not None:
                return ToolResult(
                    success=True, output=fb, tool_name=self.name,
                    attempts=attempts, used_fallback=True,
                )
            return ToolResult(success=False, output=None, error=str(e), tool_name=self.name, attempts=attempts)

    def spec(self) -> dict:
        """Format utilisé pour l'API de tool-use d'Anthropic (voir src/llm/client.py)."""
        raise NotImplementedError("Chaque outil doit définir son schéma d'appel (input_schema).")
