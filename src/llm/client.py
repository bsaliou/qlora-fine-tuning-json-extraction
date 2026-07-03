"""
Wrapper fin autour du SDK Anthropic : une méthode `complete()` pour les
appels simples (génération SQL, vérification de plausibilité), et une
méthode `chat_with_tools()` pour la boucle d'agent proprement dite (gère
le format natif de tool-use de l'API Messages).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from anthropic import Anthropic

from src.config import CONFIG


@dataclass
class ToolCallRequest:
    tool_name: str
    tool_input: dict
    tool_use_id: str


@dataclass
class LLMTurnResult:
    text: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    stop_reason: str = ""
    raw_content: list = field(default_factory=list)


class LLMClient:
    def __init__(self, cfg=CONFIG.llm):
        self.cfg = cfg
        self._client = Anthropic(api_key=cfg.api_key)

    def complete(self, prompt: str, max_tokens: int = 512, system: str | None = None) -> str:
        """Appel simple, sans tools — utilisé par les outils eux-mêmes (ex: génération SQL)."""
        resp = self._client.messages.create(
            model=self.cfg.model,
            max_tokens=max_tokens,
            temperature=self.cfg.temperature,
            system=system or "",
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    def chat_with_tools(
        self,
        messages: list[dict],
        tool_specs: list[dict],
        system: str,
        max_tokens: int = 1024,
    ) -> LLMTurnResult:
        """
        Un tour de conversation avec accès aux outils. Le LLM peut soit
        répondre directement en texte, soit demander un ou plusieurs appels
        d'outils (`stop_reason == "tool_use"`), auquel cas c'est à la boucle
        de l'agent (src/agent/core.py) d'exécuter ces outils et de renvoyer
        les résultats dans le tour suivant.
        """
        resp = self._client.messages.create(
            model=self.cfg.model,
            max_tokens=max_tokens,
            temperature=self.cfg.temperature,
            system=system,
            messages=messages,
            tools=tool_specs,
        )

        text_parts = [b.text for b in resp.content if b.type == "text"]
        tool_calls = [
            ToolCallRequest(tool_name=b.name, tool_input=b.input, tool_use_id=b.id)
            for b in resp.content
            if b.type == "tool_use"
        ]

        return LLMTurnResult(
            text=" ".join(text_parts).strip(),
            tool_calls=tool_calls,
            stop_reason=resp.stop_reason,
            raw_content=resp.content,
        )
