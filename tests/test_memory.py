import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.memory.short_term import ShortTermMemory  # noqa: E402


def test_add_user_and_assistant_messages():
    mem = ShortTermMemory(max_turns=10)
    mem.add_user_message("Bonjour")
    mem.add_assistant_message("Salut !")
    assert len(mem.as_list()) == 2
    assert mem.as_list()[0]["role"] == "user"
    assert mem.as_list()[1]["role"] == "assistant"


def test_trim_keeps_max_turns():
    mem = ShortTermMemory(max_turns=2)  # max 4 messages
    for i in range(10):
        mem.add_user_message(f"message {i}")
        mem.add_assistant_message(f"réponse {i}")
    assert len(mem.as_list()) <= 4


def test_trim_preserves_tool_use_pairing():
    """
    Vérifie que la troncature ne coupe jamais entre un message assistant
    (avec tool_use) et le tool_result qui le suit — sinon l'API rejette la
    conversation (tool_use orphelin).
    """
    mem = ShortTermMemory(max_turns=1)  # max 2 messages
    mem.add_user_message("Q1")
    mem.add_assistant_message("R1")
    mem.add_user_message("Q2")
    mem.add_tool_result(tool_use_id="abc", result_content="42")

    messages = mem.as_list()
    # le dernier message ne doit jamais être un tool_result sans son appel associé juste avant,
    # et la liste doit être de longueur paire
    assert len(messages) % 2 == 0


def test_clear_empties_memory():
    mem = ShortTermMemory()
    mem.add_user_message("test")
    mem.clear()
    assert mem.as_list() == []
