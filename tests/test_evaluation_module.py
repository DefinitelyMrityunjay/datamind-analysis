"""
tests/test_evaluation_module.py — Unit tests for Module 4: Evaluation Module.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.modules.evaluation_module import EvaluationModule, QueryRecord, SQLNormalizer
from pipeline.modules.execution_module import ErrorType, ExecutionResult
from pipeline.modules.llm_module import LLMResponse


def make_llm_resp(qid, sql, success=True, latency=0.5, tokens=80, retries=0):
    return LLMResponse(
        query_id=qid,
        generated_sql=sql,
        confidence=0.9,
        raw_response=f'{{"sql": "{sql}", "confidence": 0.9}}',
        latency_seconds=latency,
        prompt_tokens=tokens // 2,
        completion_tokens=tokens // 2,
        total_tokens=tokens,
        retry_count=retries,
        success=success,
        model_name="mistral",
        prompt_version="v1.0",
    )


def make_exec_result(qid, rows, success=True, error_type=ErrorType.NONE):
    return ExecutionResult(
        query_id=qid,
        generated_sql="SELECT COUNT(*) FROM employees;",
        success=success,
        rows=rows,
        columns=["count"],
        error_type=error_type,
    )


class TestSQLNormalizer:
    def test_upper_cases(self):
        assert SQLNormalizer.normalize("select * from t") == "SELECT * FROM T"

    def test_strips_semicolon(self):
        assert SQLNormalizer.normalize("SELECT 1;") == "SELECT 1"

    def test_collapses_whitespace(self):
        assert SQLNormalizer.normalize("SELECT   *   FROM   t") == "SELECT * FROM T"

    def test_normalizes_quotes(self):
        n = SQLNormalizer.normalize('SELECT "col" FROM t')
        assert '"' not in n


class TestEvaluationModule:
    def setup_method(self):
        self.eval_mod = EvaluationModule(consistency_runs=3)

    def _base_record(self, qid="Q001"):
        return QueryRecord(
            query_id=qid,
            input_query="How many employees?",
            expected_sql="SELECT COUNT(*) FROM employees;",
            complexity="simple",
            tags=["count"],
            prompt_version="v1.0",
            prompt_mode="zero_shot",
        )

    def test_exact_match_true(self):
        rec = self._base_record()
        rec.llm_responses = [make_llm_resp("Q001", "SELECT COUNT(*) FROM employees;")] * 3
        rec.exec_results = [make_exec_result("Q001", [[10]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.exact_match is True

    def test_exact_match_false(self):
        rec = self._base_record()
        rec.llm_responses = [make_llm_resp("Q001", "SELECT * FROM employees;")] * 3
        rec.exec_results = [make_exec_result("Q001", [[10]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.exact_match is False

    def test_execution_correct_with_matching_rows(self):
        rec = self._base_record()
        rec.ref_result = make_exec_result("Q001_ref", [[10]])
        rec.llm_responses = [make_llm_resp("Q001", "SELECT COUNT(*) FROM employees;")] * 3
        rec.exec_results = [make_exec_result("Q001", [[10]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.execution_correct is True

    def test_execution_incorrect_with_different_rows(self):
        rec = self._base_record()
        rec.ref_result = make_exec_result("Q001_ref", [[10]])
        rec.llm_responses = [make_llm_resp("Q001", "SELECT 5;")] * 3
        rec.exec_results = [make_exec_result("Q001", [[5]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.execution_correct is False

    def test_success_rate_all_success(self):
        rec = self._base_record()
        rec.llm_responses = [make_llm_resp("Q001", "SELECT COUNT(*) FROM employees;")] * 3
        rec.exec_results = [make_exec_result("Q001", [[10]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.success_rate == 1.0

    def test_success_rate_partial(self):
        rec = self._base_record()
        rec.llm_responses = [
            make_llm_resp("Q001", "SELECT COUNT(*) FROM employees;", success=True),
            make_llm_resp("Q001", "", success=False),
            make_llm_resp("Q001", "SELECT COUNT(*) FROM employees;", success=True),
        ]
        rec.exec_results = [make_exec_result("Q001", [[10]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.success_rate == pytest.approx(2 / 3)

    def test_sql_variance_consistent(self):
        rec = self._base_record()
        rec.llm_responses = [make_llm_resp("Q001", "SELECT COUNT(*) FROM employees;")] * 3
        rec.exec_results = [make_exec_result("Q001", [[10]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.sql_variance == 0.0

    def test_avg_latency_computed(self):
        rec = self._base_record()
        rec.llm_responses = [
            make_llm_resp("Q001", "SELECT 1;", latency=1.0),
            make_llm_resp("Q001", "SELECT 1;", latency=2.0),
            make_llm_resp("Q001", "SELECT 1;", latency=3.0),
        ]
        rec.exec_results = [make_exec_result("Q001", [[1]])] * 3
        result = self.eval_mod.evaluate(rec)
        assert result.avg_latency == pytest.approx(2.0)

    def test_compute_summary_keys(self):
        rec = self._base_record()
        rec.llm_responses = [make_llm_resp("Q001", "SELECT COUNT(*) FROM employees;")] * 3
        rec.exec_results = [make_exec_result("Q001", [[10]])] * 3
        rec = self.eval_mod.evaluate(rec)
        summary = self.eval_mod.compute_summary([rec])
        assert "total_queries" in summary
        assert "exact_match_accuracy_pct" in summary
        assert "execution_accuracy_pct" in summary
        assert "reliability_pct" in summary
        assert "avg_latency_seconds" in summary
        assert "accuracy_by_complexity" in summary
        assert "error_distribution" in summary
