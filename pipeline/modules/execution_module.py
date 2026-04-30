"""
Module 3: Execution Module
Runs generated SQL against a SQLite (or PostgreSQL) database and
classifies failures into typed error categories.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error taxonomy
# ---------------------------------------------------------------------------

class ErrorType(str, Enum):
    """Classification of SQL execution failures."""
    NONE         = "none"
    SYNTAX       = "SyntaxError"
    MISSING_COL  = "MissingColumn"
    MISSING_TABLE = "MissingTable"
    LOGICAL      = "LogicalError"
    HALLUCINATION = "Hallucination"
    TIMEOUT      = "Timeout"
    UNKNOWN      = "Unknown"


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    """Outcome of executing one SQL statement."""
    query_id: str
    generated_sql: str
    success: bool
    rows: List[Any] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    error_type: ErrorType = ErrorType.NONE
    error_message: Optional[str] = None
    execution_latency_seconds: float = 0.0

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def as_comparable(self):
        """Return a hashable, order-insensitive representation of results."""
        return frozenset(tuple(r) for r in self.rows)


# ---------------------------------------------------------------------------
# Error Classifier
# ---------------------------------------------------------------------------

class ErrorClassifier:
    """Heuristically maps raw exception messages to :class:`ErrorType`."""

    @staticmethod
    def classify(sql: str, exception: Exception) -> ErrorType:
        msg = str(exception).lower()
        sql_lower = sql.lower()

        if "syntax error" in msg:
            return ErrorType.SYNTAX
        if "no such column" in msg:
            if any(f not in sql_lower for f in ["select", "from"]):
                return ErrorType.HALLUCINATION
            return ErrorType.MISSING_COL
        if "no such table" in msg:
            return ErrorType.MISSING_TABLE
        if "timeout" in msg or "timed out" in msg:
            return ErrorType.TIMEOUT
        if "operational" in msg or "parse" in msg:
            return ErrorType.SYNTAX

        # Hallucination: SQL references objects not in schema
        hallucination_markers = [
            "no such", "unknown", "undefined", "does not exist"
        ]
        if any(m in msg for m in hallucination_markers):
            return ErrorType.HALLUCINATION

        return ErrorType.UNKNOWN


# ---------------------------------------------------------------------------
# Execution Module
# ---------------------------------------------------------------------------

class ExecutionModule:
    """
    Module 3: SQL Execution.

    Executes generated SQL against a SQLite database, captures results,
    and classifies any errors encountered.
    """

    def __init__(self, db_path: str | Path) -> None:
        """
        Parameters
        ----------
        db_path:
            Path to the SQLite database file. Will be created if absent.
        """
        self.db_path = Path(db_path)
        self._classifier = ErrorClassifier()
        self._ensure_db()
        logger.info("ExecutionModule ready | db=%s", self.db_path)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _ensure_db(self) -> None:
        """Create database file and seed it with research sample tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            self._seed_schema(conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _seed_schema(self, conn: sqlite3.Connection) -> None:
        """Create and populate the research dataset schema if not present."""
        ddl = """
        CREATE TABLE IF NOT EXISTS departments (
            dept_id   INTEGER PRIMARY KEY,
            name      TEXT NOT NULL,
            location  TEXT
        );

        CREATE TABLE IF NOT EXISTS employees (
            emp_id    INTEGER PRIMARY KEY,
            name      TEXT NOT NULL,
            dept_id   INTEGER REFERENCES departments(dept_id),
            salary    REAL,
            hire_date TEXT,
            status    TEXT DEFAULT 'Active'
        );

        CREATE TABLE IF NOT EXISTS products (
            product_id   INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category     TEXT,
            unit_price   REAL,
            stock        INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id    INTEGER PRIMARY KEY,
            emp_id      INTEGER REFERENCES employees(emp_id),
            order_date  TEXT,
            status      TEXT DEFAULT 'Pending',
            total       REAL
        );

        CREATE TABLE IF NOT EXISTS order_items (
            item_id     INTEGER PRIMARY KEY,
            order_id    INTEGER REFERENCES orders(order_id),
            product_id  INTEGER REFERENCES products(product_id),
            quantity    INTEGER,
            unit_price  REAL
        );

        CREATE TABLE IF NOT EXISTS sales (
            sale_id     INTEGER PRIMARY KEY,
            product_id  INTEGER REFERENCES products(product_id),
            emp_id      INTEGER REFERENCES employees(emp_id),
            sale_date   TEXT,
            amount      REAL,
            region      TEXT
        );
        """
        conn.executescript(ddl)

        # Seed only if empty
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM departments;")
        if cur.fetchone()[0] == 0:
            self._seed_data(conn)
        conn.commit()

    def _seed_data(self, conn: sqlite3.Connection) -> None:
        """Insert sample rows for all tables."""
        conn.executemany(
            "INSERT INTO departments VALUES (?,?,?)",
            [
                (1, "Engineering",  "New York"),
                (2, "Marketing",    "Los Angeles"),
                (3, "Finance",      "Chicago"),
                (4, "HR",           "Austin"),
                (5, "Operations",   "Seattle"),
            ],
        )
        conn.executemany(
            "INSERT INTO employees VALUES (?,?,?,?,?,?)",
            [
                (1, "Alice Johnson", 1, 95000, "2020-03-15", "Active"),
                (2, "Bob Smith",     2, 72000, "2019-07-22", "Active"),
                (3, "Carol White",   1, 105000,"2018-01-10", "Active"),
                (4, "David Brown",   3, 88000, "2021-09-01", "Active"),
                (5, "Eve Davis",     4, 65000, "2022-05-30", "Active"),
                (6, "Frank Miller",  5, 78000, "2020-11-14", "Inactive"),
                (7, "Grace Wilson",  2, 69000, "2023-02-28", "Active"),
                (8, "Henry Moore",   1, 115000,"2017-06-19", "Active"),
                (9, "Iris Taylor",   3, 91000, "2019-12-05", "Active"),
                (10,"Jack Anderson", 5, 83000, "2021-04-17", "Active"),
            ],
        )
        conn.executemany(
            "INSERT INTO products VALUES (?,?,?,?,?)",
            [
                (1, "Laptop Pro",    "Electronics", 1299.99, 50),
                (2, "Wireless Mouse","Electronics",   29.99,200),
                (3, "Desk Chair",    "Furniture",    349.00,  30),
                (4, "Monitor 27\"",  "Electronics",  399.99,  75),
                (5, "Keyboard",      "Electronics",   79.99, 150),
                (6, "Standing Desk", "Furniture",    599.00,  20),
                (7, "Webcam HD",     "Electronics",   89.99, 120),
                (8, "USB Hub",       "Electronics",   39.99, 300),
                (9, "Notebook",      "Stationery",     4.99, 500),
                (10,"Pen Set",       "Stationery",     9.99, 400),
            ],
        )
        conn.executemany(
            "INSERT INTO orders VALUES (?,?,?,?,?)",
            [
                (1,  1, "2024-01-15", "Shipped",   1329.98),
                (2,  2, "2024-02-20", "Pending",    429.00),
                (3,  3, "2024-03-10", "Shipped",    479.98),
                (4,  4, "2024-04-05", "Processing", 599.00),
                (5,  5, "2024-05-18", "Shipped",     89.97),
                (6,  6, "2024-06-22", "Cancelled",  349.00),
                (7,  7, "2024-07-30", "Shipped",    119.98),
                (8,  8, "2023-11-11", "Shipped",   1699.98),
                (9,  9, "2023-12-25", "Pending",    479.98),
                (10,10, "2024-01-01", "Shipped",    649.99),
            ],
        )
        conn.executemany(
            "INSERT INTO order_items VALUES (?,?,?,?,?)",
            [
                (1,  1, 1, 1, 1299.99),
                (2,  1, 2, 1,   29.99),
                (3,  2, 3, 1,  349.00),
                (4,  2, 2, 2,   29.99),
                (5,  3, 4, 1,  399.99),
                (6,  3, 5, 1,   79.99),
                (7,  4, 6, 1,  599.00),
                (8,  5, 2, 3,   29.99),
                (9,  6, 3, 1,  349.00),
                (10, 7, 5, 1,   79.99),
                (11, 7, 2, 1,   29.99),
                (12, 8, 1, 1, 1299.99),
                (13, 8, 4, 1,  399.99),
                (14, 9, 4, 1,  399.99),
                (15,10, 1, 1, 1299.99),
            ],
        )
        conn.executemany(
            "INSERT INTO sales VALUES (?,?,?,?,?,?)",
            [
                (1,  1, 1, "2024-01-15", 1299.99, "East"),
                (2,  2, 2, "2024-01-20",   29.99, "West"),
                (3,  3, 3, "2024-02-10",  349.00, "East"),
                (4,  4, 4, "2024-02-25",  399.99, "Central"),
                (5,  5, 5, "2024-03-05",   79.99, "West"),
                (6,  1, 6, "2024-03-18",  599.00, "West"),
                (7,  7, 7, "2024-04-02",   89.99, "East"),
                (8,  2, 8, "2024-04-15",   39.99, "Central"),
                (9,  1, 9, "2024-05-01", 1299.99, "East"),
                (10, 4,10, "2024-05-20",  399.99, "Central"),
            ],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, query_id: str, sql: str) -> ExecutionResult:
        """
        Execute a SQL statement and return an :class:`ExecutionResult`.

        Parameters
        ----------
        query_id:
            Unique identifier for logging correlation.
        sql:
            The SQL string to execute.

        Returns
        -------
        ExecutionResult
        """
        if not sql or not sql.strip():
            return ExecutionResult(
                query_id=query_id,
                generated_sql=sql,
                success=False,
                error_type=ErrorType.SYNTAX,
                error_message="Empty SQL statement.",
            )

        t0 = time.perf_counter()
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                cur.execute(sql)
                raw_rows = cur.fetchall()
                columns = [d[0] for d in cur.description] if cur.description else []
                rows = [list(r) for r in raw_rows]

            latency = time.perf_counter() - t0
            logger.debug("[%s] SQL OK | rows=%d lat=%.3fs", query_id, len(rows), latency)
            return ExecutionResult(
                query_id=query_id,
                generated_sql=sql,
                success=True,
                rows=rows,
                columns=columns,
                execution_latency_seconds=latency,
            )

        except sqlite3.OperationalError as exc:
            latency = time.perf_counter() - t0
            etype = self._classifier.classify(sql, exc)
            logger.warning("[%s] SQL error (%s): %s", query_id, etype.value, exc)
            return ExecutionResult(
                query_id=query_id,
                generated_sql=sql,
                success=False,
                error_type=etype,
                error_message=str(exc),
                execution_latency_seconds=latency,
            )

        except Exception as exc:
            latency = time.perf_counter() - t0
            logger.error("[%s] Unexpected error: %s", query_id, exc)
            return ExecutionResult(
                query_id=query_id,
                generated_sql=sql,
                success=False,
                error_type=ErrorType.UNKNOWN,
                error_message=str(exc),
                execution_latency_seconds=latency,
            )

    def execute_reference(self, query_id: str, sql: str) -> ExecutionResult:
        """Execute the ground-truth expected SQL (for comparison)."""
        return self.execute(f"{query_id}_ref", sql)
