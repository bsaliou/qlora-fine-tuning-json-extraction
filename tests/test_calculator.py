import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.base import PermanentToolError  # noqa: E402
from src.tools.calculator import CalculatorTool  # noqa: E402


@pytest.fixture
def calc():
    return CalculatorTool()


def test_basic_arithmetic(calc):
    result = calc.run(expression="2 + 3 * 4")
    assert result.success
    assert result.output == 14


def test_parentheses_and_division(calc):
    result = calc.run(expression="(89.90 + 24.90) * 2")
    assert result.success
    assert abs(result.output - 229.6) < 1e-6


def test_rejects_function_calls(calc):
    result = calc.run(expression="__import__('os').system('echo hacked')")
    assert not result.success


def test_rejects_attribute_access(calc):
    result = calc.run(expression="().__class__")
    assert not result.success


def test_rejects_invalid_syntax(calc):
    result = calc.run(expression="2 + ")
    assert not result.success
