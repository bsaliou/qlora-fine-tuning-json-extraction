"""
Crée une base SQLite d'exemple (schéma e-commerce simplifié) pour que
l'agent ait une vraie base à interroger. Volontairement multi-table
(customers, products, orders, order_items) pour que les questions
nécessitent des JOIN — sinon la génération de SQL par le LLM n'a rien
d'intéressant à démontrer.

Usage :
    python src/db/setup_sample_db.py
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "sample.db"

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    country TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
"""

CUSTOMERS = [
    (1, "Julie Marchand", "julie.marchand@example.com", "France", "2024-01-12"),
    (2, "Tom Richer", "tom.richer@example.com", "Belgique", "2024-02-03"),
    (3, "Amina Belkacem", "amina.belkacem@example.com", "France", "2024-02-20"),
    (4, "Lucas Meunier", "lucas.meunier@example.com", "Suisse", "2024-03-05"),
    (5, "Sofia Rinaldi", "sofia.rinaldi@example.com", "Italie", "2024-03-18"),
    (6, "Karim Haddad", "karim.haddad@example.com", "France", "2024-04-02"),
]

PRODUCTS = [
    (1, "Baskets Trail Runner", "chaussures", 89.90),
    (2, "Sac à dos Trek 40L", "bagagerie", 129.00),
    (3, "Veste imperméable Alpine", "vêtements", 159.90),
    (4, "Montre connectée Pulse", "électronique", 199.00),
    (5, "Gourde isotherme 750ml", "accessoires", 24.90),
    (6, "T-shirt technique Merino", "vêtements", 39.90),
    (7, "Enceinte bluetooth Roam", "électronique", 79.00),
]

ORDERS = [
    (1, 1, "2024-05-02", "livree"),
    (2, 1, "2024-06-14", "livree"),
    (3, 2, "2024-05-20", "en_cours"),
    (4, 3, "2024-06-01", "livree"),
    (5, 4, "2024-06-10", "annulee"),
    (6, 5, "2024-06-15", "livree"),
    (7, 6, "2024-06-18", "en_cours"),
    (8, 3, "2024-06-22", "livree"),
]

ORDER_ITEMS = [
    (1, 1, 1, 1),
    (2, 1, 5, 2),
    (3, 2, 3, 1),
    (4, 3, 2, 1),
    (5, 4, 4, 1),
    (6, 4, 5, 1),
    (7, 5, 1, 1),
    (8, 6, 6, 3),
    (9, 7, 7, 1),
    (10, 8, 2, 1),
    (11, 8, 3, 1),
]


def build_database(db_path: Path = DB_PATH, overwrite: bool = True) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(SCHEMA)

    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", CUSTOMERS)
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", ORDERS)
    cur.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?)", ORDER_ITEMS)

    conn.commit()
    conn.close()
    print(f"✅ Base de données créée : {db_path}")


if __name__ == "__main__":
    build_database()
