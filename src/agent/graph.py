"""
La même logique d'agent que src/agent/core.py, réimplémentée avec
LangGraph. L'objectif n'est PAS d'utiliser cette version en production dans
ce projet (voir docs/DESIGN_CHOICES.md §1 pour la raison), mais de montrer,
en les mettant côte à côte, ce qu'un framework haut-niveau automatise
réellement : la gestion de l'état entre noeuds et le routing conditionnel,
pas la logique métier elle-même (celle-ci reste la même dans les deux cas).

Graphe :

    START -> agent_node -> (tool_use ? -> tool_node -> agent_node : END)

Usage :
    python -c "from src.agent.graph import build_graph, run_graph; \
               print(run_graph(build_graph(), 'Quel client a le plus dépensé ?'))"
"""
from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from src.agent.core import SYSTEM_PROMPT_TEMPLATE, _serialize
from src.config import CONFIG
from src.llm.client import LLMClient
from src.memory.long_term import LongTermMemory
from src.tools.registry import ToolRegistry


class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    system_prompt: str


def build_graph(
    tool_registry: ToolRegistry | None = None,
    llm_client: LLMClient | None = None,
    long_term_memory: LongTermMemory | None = None,
):
    tools = tool_registry or ToolRegistry()
    llm = llm_client or LLMClient()
    long_term = long_term_memory or LongTermMemory()

    def agent_node(state: GraphState) -> dict:
        turn = llm.chat_with_tools(
            messages=state["messages"], tool_specs=tools.specs(), system=state["system_prompt"]
        )
        # LangGraph attend un message au format {"role": ..., "content": ...}
        if turn.stop_reason == "tool_use":
            return {"messages": [{"role": "assistant", "content": turn.raw_content}]}
        return {"messages": [{"role": "assistant", "content": turn.text}]}

    def tool_node(state: GraphState) -> dict:
        last_message = state["messages"][-1]
        tool_use_blocks = [b for b in last_message["content"] if getattr(b, "type", None) == "tool_use"]

        results = []
        for block in tool_use_blocks:
            if block.name not in tools:
                content = f"Outil inconnu : {block.name}"
                is_error = True
            else:
                tool = tools.get(block.name)
                result = tool.run(max_retries=CONFIG.agent_loop.max_tool_retries, **block.input)
                content = (
                    str(_serialize(result.output)) if result.success else f"ERREUR: {result.error}"
                )
                is_error = not result.success

            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error}
            )

        return {"messages": [{"role": "user", "content": results}]}

    def should_continue(state: GraphState) -> str:
        last_message = state["messages"][-1]
        content = last_message["content"]
        has_tool_use = isinstance(content, list) and any(
            getattr(b, "type", None) == "tool_use" for b in content
        )
        return "tools" if has_tool_use else END

    graph = StateGraph(GraphState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


def run_graph(compiled_graph, user_query: str, long_term_memory: LongTermMemory | None = None) -> str:
    long_term = long_term_memory or LongTermMemory()
    memory_block = long_term.format_for_prompt(user_query)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(long_term_memory_block=memory_block)

    final_state = compiled_graph.invoke(
        {"messages": [{"role": "user", "content": user_query}], "system_prompt": system_prompt},
        config={"recursion_limit": CONFIG.agent_loop.max_steps * 2},
    )
    last_message = final_state["messages"][-1]
    return last_message["content"] if isinstance(last_message["content"], str) else ""
