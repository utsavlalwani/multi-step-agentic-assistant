# tool definitions (web search, SQL, calculator)

import sqlite3
import math
import re
import os
import pathlib
from langchain_core.tools import tool

DB_PATH = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "knowledge.db"
from langchain_community.tools import DuckDuckGoSearchRun
from dotenv import load_dotenv

load_dotenv()


# --- Tool 1: Web Search --------------------------------------------
_ddg_search = DuckDuckGoSearchRun()

@tool
def web_search(query: str) -> str:
    """
    Searches the web for current information, recent news, or any facts that require up-to-date knowledge. To be used when the answer cannot come from a database or a calculation.
    :param query: (Input) a clear search query string.
    """
    try:
        result = _ddg_search.run(query)
        return result if result else "No results found for this query."
    except Exception as e:
        return f"Search failed: {str(e)}. Try rephrasing the query."


# --- Tool 2: SQL Lookup ---------------------------------------------
def setup_demo_db():
    """
    Creates a demo SQLite DB with some sample business data.
    """
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT,
            category TEXT,
            price REAL,
            stock INTEGER
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS sales (
            id INTEGER PRIMARY KEY,
            product_id INTEGER,
            quantity INTEGER,
            sale_date TEXT,
            revenue REAL
        )
    """)

    # Inserting Sample Data only if empty
    if conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO products VALUES (?,?,?,?,?)",
            [
                (1, "Laptop Pro", "Electronics", 1299, 45),
                (2, "Wireless Mouse", "Electronics", 29.99, 200),
                (3, "Office Chair", "Furniture", 349.99, 30),
                (4, "Standing Desk", "Furniture", 599.99, 15),
                (5, "Monitor 4k", "Electronics", 449.99, 60),
            ]
        )
        conn.executemany(
            "INSERT INTO sales VALUES (?,?,?,?,?)",
            [
                (1, 1, 5, "2024-01-15", 6499.95),
                (2, 2, 20, "2024-01-15", 599.80),
                (3, 5, 8, "2024-01-16", 3599.92),
                (4, 3, 3, "2024-01-17", 1049.97),
                (5, 1, 2, "2024-01-18", 2599.98),
            ]
        )

    conn.commit()
    conn.close()


@tool
def sql_lookup(query: str) -> str:
    """
    Executes a 'read-only' SQL query against the business database.
    Use it for questions about products, inventory, sales or pricing.
    Only SELECT statements are allowed.
    Example: 'SELECT name, price FROM products WHERE category = "Electronics"'
    """

    # For Safety: only allowing SELECT -- blocking any mutation attempts
    clean_query = query.strip()
    if not clean_query.upper().startswith("SELECT"):
        return "Error: Only SELECT queries are permitted."

    # Guarding against SQL injection patterns
    forbidden = ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "EXEC"]

    if any(word in clean_query.upper() for word in forbidden):
        return "Error: Query contains forbidden operations."

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(clean_query)
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return "Query returned No Results."

        # Formatting the result set (of 'rows') as a Readable Table
        col_names = rows[0].keys()
        header = " | ".join(col_names)
        separator = "-" * len(header)
        data_rows = [" | ".join(str(row[col]) for col in col_names) for row in rows]

        return f"{header}\n{separator}\n" + "\n".join(data_rows)

    except sqlite3.Error as e:
        return f"SQL Error: {str(e)}"


# --- Tool 3: Calculator --------------------------------------------------
@tool
def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression safely.
    Use it for arithmetic, percentages, unit conversions, financial calculations.
    Examples: '1299.99 * 0.18', '(450 + 320) / 2', 'math.sqrt(144)'.
    """

    # Whitelist: only allow safe math operations
    # This prevents code injection via the expression string.

    # Replace math.xxx identifiers with a safe placeholder before character check
    sanitized = re.sub(r'\bmath\.[a-z]+\b', '0', expression, flags=re.IGNORECASE)
    allowed = re.compile(r'^[\d\s\+\-\*\/\(\)\.\,\%]+$')
    if not allowed.match(sanitized):
        return "Error: Expression contains invalid characters."

    try:
        # Provide only the math module -- no builtins, no imports
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation error: {str(e)}"


# Passing All the Tools in one List -- passed to the LLM for function calling
ALL_TOOLS = [web_search, sql_lookup, calculator]
