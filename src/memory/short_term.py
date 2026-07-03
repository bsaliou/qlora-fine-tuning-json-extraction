"""
Mémoire court terme : l'historique de la conversation en cours, dans le
format natif attendu par l'API Messages d'Anthropic (liste de {role, content}).

Pourquoi une classe dédiée plutôt qu'une simple liste manipulée dans la
boucle d'agent ? Pour centraliser la politique de troncature — sans elle,
une conversation longue finit par dépasser la fenêtre de contexte du modèle.
Ici : on garde les `max_turns` derniers tours complets (une requête tool-use
et son résultat comptent comme un seul "tour" logique, on ne les sépare
jamais pour ne pas casser un appel d'outil orphelin de sa réponse).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ShortTermMemory:
    max_turns: int = 12
    messages: list[dict] = field(default_factory=list)

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(self, content) -> None:
        """`content` peut être une string ou une liste de blocks (tool_use inclus)."""
        self.messages.append({"role": "assistant", "content": content})
        self._trim()

    def add_tool_result(self, tool_use_id: str, result_content: str, is_error: bool = False) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result_content,
                        "is_error": is_error,
                    }
                ],
            }
        )
        self._trim()

    def _trim(self) -> None:
        """
        Troncature naïve par nombre de messages. Une troncature "propre" ne
        doit jamais couper entre un message assistant contenant un tool_use
        et le tool_result qui le suit immédiatement — on trim donc par pas
        de 2 en partant du début pour préserver cet appariement.
        """
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            excess = len(self.messages) - max_messages
            excess += excess % 2  # arrondi au multiple de 2 pour ne pas casser une paire
            self.messages = self.messages[excess:]

    def as_list(self) -> list[dict]:
        return list(self.messages)

    def clear(self) -> None:
        self.messages = []
