from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    model: str = os.getenv("AGENT_MODEL", "claude-sonnet-4-6")
    temperature: float = 0.0     # déterministe : on veut un comportement d'agent reproductible


@dataclass(frozen=True)
class WebSearchConfig:
    provider: str = os.getenv("WEB_SEARCH_PROVIDER", "duckduckgo")  # "duckduckgo" | "tavily"
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    max_results: int = 4


@dataclass(frozen=True)
class DatabaseConfig:
    sqlite_path: str = os.getenv("SQLITE_DB_PATH", str(ROOT_DIR / "data" / "sample.db"))


@dataclass(frozen=True)
class MemoryConfig:
    long_term_dir: str = os.getenv("LONG_TERM_MEMORY_DIR", str(ROOT_DIR / "memory_store"))
    long_term_collection: str = os.getenv("LONG_TERM_MEMORY_COLLECTION", "agent_long_term_memory")
    short_term_max_turns: int = int(os.getenv("SHORT_TERM_MEMORY_MAX_TURNS", 12))
    # Nombre de souvenirs long terme réinjectés dans le contexte à chaque tour
    long_term_top_k: int = 3


@dataclass(frozen=True)
class AgentLoopConfig:
    max_steps: int = int(os.getenv("MAX_AGENT_STEPS", 8))         # garde-fou anti-boucle infinie
    max_tool_retries: int = int(os.getenv("MAX_TOOL_RETRIES", 2))


@dataclass(frozen=True)
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    web_search: WebSearchConfig = field(default_factory=WebSearchConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    agent_loop: AgentLoopConfig = field(default_factory=AgentLoopConfig)


CONFIG = Config()
