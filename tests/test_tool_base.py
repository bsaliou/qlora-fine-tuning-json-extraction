import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.base import PermanentToolError, Tool, TransientToolError  # noqa: E402


class FlakyTool(Tool):
    """Outil factice qui échoue N fois puis réussit — simule une erreur réseau transitoire."""

    name = "flaky"
    description = "test"

    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls = 0

    def _run(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise TransientToolError(f"échec simulé #{self.calls}")
        return "succès"


class AlwaysFailingTool(Tool):
    name = "always_fails"
    description = "test"

    def _run(self, **kwargs):
        raise TransientToolError("toujours en échec")

    def fallback(self, error, **kwargs):
        return "résultat de secours"


class PermanentErrorTool(Tool):
    name = "permanent_error"
    description = "test"

    def _run(self, **kwargs):
        raise PermanentToolError("erreur non récupérable")


def test_tool_succeeds_after_retries():
    tool = FlakyTool(fail_times=2)
    result = tool.run(max_retries=3)
    assert result.success
    assert result.output == "succès"
    assert result.attempts == 3


def test_tool_fails_after_exhausting_retries_without_fallback():
    tool = FlakyTool(fail_times=10)
    result = tool.run(max_retries=2)
    assert not result.success
    assert result.attempts == 3  # 1 essai initial + 2 retries


def test_tool_uses_fallback_when_available():
    tool = AlwaysFailingTool()
    result = tool.run(max_retries=1)
    assert result.success
    assert result.used_fallback
    assert result.output == "résultat de secours"


def test_permanent_error_does_not_retry():
    tool = PermanentErrorTool()
    result = tool.run(max_retries=5)
    assert not result.success
    assert result.attempts == 1  # aucune tentative supplémentaire pour une erreur permanente
