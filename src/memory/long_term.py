"""
Mémoire long terme : persiste des faits/préférences au-delà d'une seule
session de conversation (ex: "l'utilisateur travaille pour le service
client Europe", "l'utilisateur préfère les montants en EUR"), et les
réinjecte dans le contexte par similarité au début de chaque nouveau tour
— même mécanisme de retrieval que le projet RAG (réutilisation volontaire
du même pattern embeddings + Chroma, voir docs/DESIGN_CHOICES.md §4).

Différence clé avec la mémoire court terme : elle n'est pas remise à zéro
entre deux sessions (persistée sur disque via Chroma), et elle ne stocke
pas la conversation brute mais des faits extraits/résumés — le but n'est
pas de rejouer l'historique mais de retenir des éléments utiles à long terme.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import CONFIG


@dataclass
class MemoryItem:
    text: str
    timestamp: str
    score: float = 0.0


class LongTermMemory:
    def __init__(self, cfg=CONFIG.memory):
        self.cfg = cfg
        self._embedder = SentenceTransformer("all-MiniLM-L6-v2")  # léger, suffisant pour ce volume
        self._client = chromadb.PersistentClient(path=cfg.long_term_dir)
        self._collection = self._client.get_or_create_collection(
            name=cfg.long_term_collection, metadata={"hnsw:space": "cosine"}
        )

    def remember(self, fact: str) -> None:
        """Stocke un fait durable. Appelé explicitement par l'agent (pas à chaque message)."""
        embedding = self._embedder.encode([fact], normalize_embeddings=True)[0]
        self._collection.add(
            ids=[str(uuid.uuid4())],
            embeddings=[embedding.tolist()],
            documents=[fact],
            metadatas=[{"timestamp": datetime.now(timezone.utc).isoformat()}],
        )

    def recall(self, query: str, top_k: int | None = None) -> list[MemoryItem]:
        if self._collection.count() == 0:
            return []
        top_k = top_k or self.cfg.long_term_top_k
        embedding = self._embedder.encode([query], normalize_embeddings=True)[0]
        res = self._collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        items = []
        for i in range(len(res["ids"][0])):
            items.append(
                MemoryItem(
                    text=res["documents"][0][i],
                    timestamp=res["metadatas"][0][i].get("timestamp", ""),
                    score=1.0 - res["distances"][0][i],
                )
            )
        return items

    def format_for_prompt(self, query: str) -> str:
        """Bloc de texte prêt à être injecté dans le system prompt de l'agent."""
        items = self.recall(query)
        if not items:
            return ""
        lines = "\n".join(f"- {item.text}" for item in items)
        return f"Souvenirs pertinents des interactions précédentes :\n{lines}"
