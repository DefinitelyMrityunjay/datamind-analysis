"""
tests/test_execution_module.py — Unit tests for Module 3: Execution Module.
"""
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.modules.execution_module import ErrorClassifier, ErrorType, ExecutionModule


@pytest.fixture
def exec_mod(tmp_path):
    """Provide a fresh ExecutionModule backed by a temp SQLite DB."""
    return ExecutionModule(db_path=tmp_path / "test.db")


class TestErrorClassifier:
    def test_syntax_error(self):
        exc = Exception("syntax error near 'SELCET'")
        assert ErrorClassifier.classify("SELCET * FROM t", exc) == ErrorType.SYNTAX

    def test_missing_column(self):
        exc = Exception("no such column: foo_bar")
        assert ErrorClassifier.classify("SELECT foo_bar FROM employees", exc) in (
            ErrorType.MISSING_COL, ErrorType.HALLUCINATION
        )

    def test_missing_table(self):
        exc = Exception("no such table: ghost_table")
        assert ErrorClassifier.classify("SELECT * FROM ghost_table", exc) == ErrorType.MISSING_TABLE

    def test_timeout(self):
        exc = Exception("timeout: operation timed out")
        assert ErrorClassifier.classify("SELECT 1", exc) == ErrorType.TIMEOUT


class TestExecutionModule:
    def test_simple_count_query(self, exec_mod):
        result = exec_mod.execute("T001", "SELECT COUNT(*) FROM employees;")
        assert result.success is True
        assert result.row_count == 1
        assert result.rows[0][0] == 10  # 10 seeded employees

    def test_select_all_employees(self, exec_mod):
        result = exec_mod.execute("T002", "SELECT * FROM employees;")
        assert result.success is True
        assert result.row_count == 10

    def test_filter_active_employees(self, exec_mod):
        result = exec_mod.execute("T003", "SELECT * FROM employees WHERE status = 'Active';")
        assert result.success is True
        assert result.row_count >= 1

    def test_syntax_error_caught(self, exec_mod):
        result = exec_mod.execute("T004", "SELCET * FORM employees;")
        assert result.success is False
        assert result.error_type == ErrorType.SYNTAX

    def test_missing_table_caught(self, exec_mod):
        result = exec_mod.execute("T005", "SELECT * FROM nonexistent_table;")
        assert result.success is False
        assert result.error_type == ErrorType.MISSING_TABLE

    def test_empty_sql_caught(self, exec_mod):
        result = exec_mod.execute("T006", "")
        assert result.success is False
        assert result.error_type == ErrorType.SYNTAX

    def test_join_query(self, exec_mod):
        sql = (
            "SELECT e.name, d.name "
            "FROM employees e "
            "JOIN departments d ON e.dept_id = d.dept_id;"
        )
        result = exec_mod.execute("T007", sql)
        assert result.success is True
        assert result.row_count == 10

    def test_columns_returned(self, exec_mod):
        result = exec_mod.execute("T008", "SELECT name, salary FROM employees LIMIT 1;")
        assert result.success is True
        assert "name" in result.columns
        assert "salary" in result.columns

    def test_latency_tracked(self, exec_mod):
        result = exec_mod.execute("T009", "SELECT 1;")
        assert result.execution_latency_seconds >= 0

    def test_as_comparable_returns_frozenset(self, exec_mod):
        result = exec_mod.execute("T010", "SELECT COUNT(*) FROM employees;")
        assert isinstance(result.as_comparable(), frozenset)

    def test_execute_reference_uses_different_id(self, exec_mod):
        result = exec_mod.execute_reference("Q001", "SELECT COUNT(*) FROM employees;")
        assert "Q001_ref" in result.query_id

    def test_aggregation_avg_salary(self, exec_mod):
        result = exec_mod.execute("T011", "SELECT AVG(salary) FROM employees;")
        assert result.success is True
        assert result.rows[0][0] > 0
