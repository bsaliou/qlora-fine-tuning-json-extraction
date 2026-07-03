"""
Fait tourner la même question sur les deux implémentations (boucle maison
et LangGraph) et affiche le résultat côte à côte — utile pour vérifier
qu'elles produisent un comportement équivalent, et pour la démo en entretien.

Usage :
    python scripts/compare_implementations.py "Quel client a le plus dépensé ?"
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.core import Agent  # noqa: E402
from src.agent.graph import build_graph, run_graph  # noqa: E402


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "Quel client a le plus dépensé au total sur des commandes livrées ?"

    print(f"Question : {query}\n")

    print("=== Implémentation maison (src/agent/core.py) ===")
    t0 = time.time()
    agent = Agent()
    state = agent.run(query)
    print(f"Réponse ({time.time() - t0:.1f}s, {state.n_steps()} étapes) :")
    print(state.final_answer)

    print("\n=== Implémentation LangGraph (src/agent/graph.py) ===")
    t0 = time.time()
    graph = build_graph()
    answer = run_graph(graph, query)
    print(f"Réponse ({time.time() - t0:.1f}s) :")
    print(answer)


if __name__ == "__main__":
    main()
