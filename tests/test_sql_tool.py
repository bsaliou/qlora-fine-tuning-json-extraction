import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.sql_tool import SQLValidationError, validate_select_only  # noqa: E402


def test_valid_select_passes():
    validate_select_only("SELECT * FROM customers;")  # ne doit pas lever


def test_select_with_join_passes():
    query = """
    SELECT c.name, SUM(oi.quantity)
    FROM customers c
    JOIN orders o ON o.customer_id = c.customer_id
    JOIN order_items oi ON oi.order_id = o.order_id
    GROUP BY c.name;
    """
    validate_select_only(query)


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE customers;",
        "DELETE FROM orders;",
        "UPDATE customers SET name='x';",
        "INSERT INTO customers VALUES (1,2,3,4,5);",
        "ATTACH DATABASE 'evil.db' AS evil;",
        "PRAGMA table_info(customers);",
    ],
)
def test_forbidden_statements_are_rejected(query):
    with pytest.raises(SQLValidationError):
        validate_select_only(query)


def test_chained_statements_are_rejected():
    with pytest.raises(SQLValidationError):
        validate_select_only("SELECT * FROM customers; DROP TABLE customers;")


def test_column_named_like_forbidden_keyword_is_not_falsely_rejected():
    # "update_date" contient "update" en sous-chaîne mais n'est pas le mot-clé SQL UPDATE
    validate_select_only("SELECT update_date FROM orders;")
