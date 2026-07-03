"""
État mutable d'une exécution de l'agent — un objet unique passé/retourné à
chaque étape de la boucle, plutôt que des variables éparpillées. Ce pattern
(state object explicite) est aussi celui utilisé par LangGraph en interne ;
le reproduire à la main dans src/agent/core.py rend explicite ce qu'un
framework comme LangGraph fait pour vous — voir docs/DESIGN_CHOICES.md §1.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StepTrace:
    step_number: int
    thought: str
    tool_name: str | None
    tool_input: dict | None
    tool_output: str | None
    tool_success: bool | None
    used_fallback: bool = False


@dataclass
class AgentState:
    user_query: str
    final_answer: str | None = None
    steps: list[StepTrace] = field(default_factory=list)
    finished: bool = False
    error: str | None = None

    def add_step(self, trace: StepTrace) -> None:
        self.steps.append(trace)

    def n_steps(self) -> int:
        return len(self.steps)
