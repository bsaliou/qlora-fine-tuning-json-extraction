"""
CLI interactive : pose des questions à l'agent, affiche la trace complète
de son raisonnement (outils appelés, entrées, résultats, retries/fallbacks
utilisés) — utile pour démontrer l'orchestration en entretien, pas juste
la réponse finale.

Usage :
    python app/cli.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402

from src.agent.core import Agent  # noqa: E402

console = Console()


def print_trace(state) -> None:
    for step in state.steps:
        if step.tool_name is None:
            console.print(Panel(step.thought, title=f"Étape {step.step_number} — réponse finale", border_style="green"))
            continue

        status = "✅" if step.tool_success else "❌"
        fallback_tag = " [yellow](fallback utilisé)[/yellow]" if step.used_fallback else ""
        console.print(
            f"[bold]Étape {step.step_number}[/bold] {status} outil=[cyan]{step.tool_name}[/cyan]"
            f"{fallback_tag}  input={step.tool_input}"
        )
        preview = (step.tool_output or "")[:300]
        console.print(f"   [dim]-> {preview}[/dim]")


def main():
    console.print("[bold]Agent SQL + outils — tape 'exit' pour quitter[/bold]\n")
    agent = Agent()

    while True:
        query = console.input("\n[bold blue]Question >[/bold blue] ")
        if query.strip().lower() in {"exit", "quit"}:
            break

        state = agent.run(query)
        console.print()
        print_trace(state)
        console.print(Panel(state.final_answer or "(pas de réponse)", title="Réponse", border_style="blue"))


if __name__ == "__main__":
    main()
