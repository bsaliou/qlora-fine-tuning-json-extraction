"""
Boucle d'agent ReAct-like, écrite à la main (pas de framework haut-niveau)
pour montrer explicitement le mécanisme sous-jacent : à chaque étape, le
LLM reçoit l'historique + la liste des outils disponibles, et soit répond
directement (fin de la boucle), soit demande l'exécution d'un ou plusieurs
outils — dont les résultats sont réinjectés dans l'historique avant de
redonner la main au LLM. C'est exactement ce que fait un noeud LangGraph
"agent" + un noeud "tools" reliés par une boucle conditionnelle — voir
src/agent/graph.py pour la même logique réimplémentée avec LangGraph, et
docs/DESIGN_CHOICES.md §1 pour la comparaison des deux approches.

Garde-fous :
  - max_steps : arrête la boucle après N étapes même si le LLM ne conclut
    jamais (anti-boucle-infinie — un agent mal aligné peut sinon consommer
    un budget d'appels API illimité).
  - chaque appel d'outil passe par Tool.run() (src/tools/base.py), qui gère
    déjà retry + fallback ; la boucle n'a donc qu'à décider quoi faire du
    ToolResult final (succès -> continuer, échec -> informer le LLM et le
    laisser décider de la suite, y compris abandonner proprement).
"""
from __future__ import annotations

import json

from src.agent.state import AgentState, StepTrace
from src.config import CONFIG
from src.llm.client import LLMClient
from src.memory.long_term import LongTermMemory
from src.memory.short_term import ShortTermMemory
from src.tools.registry import ToolRegistry

SYSTEM_PROMPT_TEMPLATE = """Tu es un agent qui répond à des questions en utilisant les outils à ta disposition.

Règles :
1. Utilise un outil chaque fois qu'une information précise (donnée chiffrée, fait vérifiable) est nécessaire — ne réponds jamais "de mémoire" à une question de donnée.
2. Si un outil échoue, explique le problème à l'utilisateur plutôt que d'inventer une réponse.
3. Une fois que tu as assez d'informations, réponds directement en texte (sans appeler d'outil) pour terminer.
4. Sois concis dans ta réponse finale.

{long_term_memory_block}"""


class Agent:
    def __init__(
        self,
        tool_registry: ToolRegistry | None = None,
        llm_client: LLMClient | None = None,
        long_term_memory: LongTermMemory | None = None,
        short_term_memory: ShortTermMemory | None = None,
    ):
        self.tools = tool_registry or ToolRegistry()
        self.llm = llm_client or LLMClient()
        self.long_term = long_term_memory or LongTermMemory()
        self.short_term = short_term_memory or ShortTermMemory(max_turns=CONFIG.memory.short_term_max_turns)

    def run(self, user_query: str) -> AgentState:
        state = AgentState(user_query=user_query)
        self.short_term.add_user_message(user_query)

        memory_block = self.long_term.format_for_prompt(user_query)
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(long_term_memory_block=memory_block)

        for step_number in range(1, CONFIG.agent_loop.max_steps + 1):
            turn = self.llm.chat_with_tools(
                messages=self.short_term.as_list(),
                tool_specs=self.tools.specs(),
                system=system_prompt,
            )

            if turn.stop_reason != "tool_use":
                # le LLM a choisi de répondre directement -> fin de la boucle
                state.final_answer = turn.text
                state.finished = True
                self.short_term.add_assistant_message(turn.text)
                state.add_step(
                    StepTrace(
                        step_number=step_number, thought=turn.text,
                        tool_name=None, tool_input=None, tool_output=None, tool_success=None,
                    )
                )
                break

            # Le LLM a demandé un (ou plusieurs) appel(s) d'outil
            self.short_term.add_assistant_message(turn.raw_content)

            for call in turn.tool_calls:
                trace = self._execute_tool_call(step_number, turn.text, call.tool_name, call.tool_input)
                state.add_step(trace)

                result_content = trace.tool_output if trace.tool_success else f"ERREUR: {trace.tool_output}"
                self.short_term.add_tool_result(
                    tool_use_id=call.tool_use_id,
                    result_content=result_content,
                    is_error=not trace.tool_success,
                )

        else:
            # boucle épuisée sans conclusion (max_steps atteint)
            state.error = f"Nombre maximum d'étapes atteint ({CONFIG.agent_loop.max_steps}) sans réponse finale."
            state.final_answer = (
                "Je n'ai pas pu obtenir une réponse complète dans le nombre d'étapes imparti. "
                "Voici ce que j'ai pu observer : "
                + "; ".join(s.tool_output or "" for s in state.steps if s.tool_output)
            )

        return state

    def _execute_tool_call(
        self, step_number: int, thought: str, tool_name: str, tool_input: dict
    ) -> StepTrace:
        if tool_name not in self.tools:
            return StepTrace(
                step_number=step_number, thought=thought, tool_name=tool_name,
                tool_input=tool_input, tool_output=f"Outil inconnu : {tool_name}",
                tool_success=False,
            )

        tool = self.tools.get(tool_name)
        result = tool.run(max_retries=CONFIG.agent_loop.max_tool_retries, **tool_input)

        output_str = (
            json.dumps(_serialize(result.output), ensure_ascii=False, default=str)
            if result.success
            else result.error
        )

        return StepTrace(
            step_number=step_number,
            thought=thought,
            tool_name=tool_name,
            tool_input=tool_input,
            tool_output=output_str,
            tool_success=result.success,
            used_fallback=result.used_fallback,
        )


def _serialize(obj):
    """Rend les dataclasses des outils (SQLExecutionResult, SearchHit, ...) sérialisables en JSON."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _serialize(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, list):
        return [_serialize(x) for x in obj]
    return obj
