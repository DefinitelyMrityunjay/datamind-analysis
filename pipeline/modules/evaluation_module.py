"""
Module 4: Evaluation Module
Computes accuracy, reliability, consistency, and cost metrics for each query.
Each query is executed N times to measure output variance.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from statistics import mean, stdev
from typing import Dict, List, Optional

from pipeline.modules.execution_module import ErrorType, ExecutionResult
from pipeline.modules.llm_module import LLMResponse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-query record
# ---------------------------------------------------------------------------

@dataclass
class QueryRecord:
    """Aggregated evaluation record for a single query across all runs."""
    query_id: str
    input_query: str
    expected_sql: str
    complexity: str
    tags: List[str]
    prompt_version: str
    prompt_mode: str

    # Per-run data (one entry per consistency run)
    llm_responses: List[LLMResponse] = field(default_factory=list)
    exec_results:  List[ExecutionResult] = field(default_factory=list)
    ref_result:    Optional[ExecutionResult] = None   # ground-truth execution

    # Computed metrics (populated by EvaluationModule)
    exact_match: bool = False
    execution_correct: bool = False
    success_rate: float = 0.0
    avg_latency: float = 0.0
    avg_tokens: float = 0.0
    retry_count: int = 0
    error_type: str = ErrorType.NONE.value
    sql_variance: float = 0.0          # fraction of unique SQLs across runs

    @property
    def is_correct(self) -> bool:
        return self.exact_match or self.execution_correct


# ---------------------------------------------------------------------------
# SQL Normalizer
# ---------------------------------------------------------------------------

class SQLNormalizer:
    """Normalizes SQL strings for comparison (case, whitespace, semicolons)."""

    @staticmethod
    def normalize(sql: str) -> str:
        s = sql.strip().upper()
        s = re.sub(r"\s+", " ", s)
        s = s.rstrip(";").strip()
        s = s.replace('"', "'")
        return s


# ---------------------------------------------------------------------------
# Evaluation Module
# ---------------------------------------------------------------------------

class EvaluationModule:
    """
    Module 4: Evaluation.

    For each query:
    - Computes exact-match accuracy (SQL string comparison).
    - Computes execution correctness (result-set comparison).
    - Measures reliability across N consistency runs.
    - Tracks cost: latency and token usage.
    - Classifies error types.
    """

    def __init__(self, consistency_runs: int = 3) -> None:
        """
        Parameters
        ----------
        consistency_runs:
            Number of times each query is evaluated for variance measurement.
        """
        self.consistency_runs = consistency_runs
        self._normalizer = SQLNormalizer()
        logger.info("EvaluationModule ready | consistency_runs=%d", consistency_runs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, record: QueryRecord) -> QueryRecord:
        """
        Compute all metrics for a QueryRecord populated with per-run data.

        Parameters
        ----------
        record:
            A :class:`QueryRecord` whose ``llm_responses`` and
            ``exec_results`` lists have been populated by the runner.

        Returns
        -------
        The same record with all metric fields populated.
        """
        record.exact_match        = self._compute_exact_match(record)
        record.execution_correct  = self._compute_execution_correct(record)
        record.success_rate       = self._compute_success_rate(record)
        record.avg_latency        = self._compute_avg_latency(record)
        record.avg_tokens         = self._compute_avg_tokens(record)
        record.retry_count        = self._compute_total_retries(record)
        record.error_type         = self._determine_error_type(record)
        record.sql_variance       = self._compute_sql_variance(record)

        logger.info(
            "[%s] exact=%s exec_ok=%s success=%.0f%% lat=%.2fs err=%s",
            record.query_id,
            record.exact_match,
            record.execution_correct,
            record.success_rate * 100,
            record.avg_latency,
            record.error_type,
        )
        return record

    # ------------------------------------------------------------------
    # Accuracy
    # ------------------------------------------------------------------

    def _compute_exact_match(self, record: QueryRecord) -> bool:
        """True if the majority of runs produce SQL matching the ground-truth."""
        if not record.llm_responses:
            return False
        norm_expected = self._normalizer.normalize(record.expected_sql)
        matches = sum(
            1 for r in record.llm_responses
            if self._normalizer.normalize(r.generated_sql) == norm_expected
        )
        return matches > len(record.llm_responses) / 2

    def _compute_execution_correct(self, record: QueryRecord) -> bool:
        """
        True if the majority of execution result-sets match the reference.
        Uses an order-insensitive frozenset comparison.
        """
        if record.ref_result is None or not record.ref_result.success:
            return False
        if not record.exec_results:
            return False

        ref_set = record.ref_result.as_comparable()
        correct = sum(
            1 for er in record.exec_results
            if er.success and er.as_comparable() == ref_set
        )
        return correct > len(record.exec_results) / 2

    # ------------------------------------------------------------------
    # Reliability
    # ------------------------------------------------------------------

    def _compute_success_rate(self, record: QueryRecord) -> float:
        if not record.llm_responses:
            return 0.0
        successes = sum(1 for r in record.llm_responses if r.success)
        return successes / len(record.llm_responses)

    def _compute_total_retries(self, record: QueryRecord) -> int:
        return sum(r.retry_count for r in record.llm_responses)

    def _determine_error_type(self, record: QueryRecord) -> str:
        """Return the most common error type across all runs."""
        if record.success_rate == 1.0:
            return ErrorType.NONE.value

        # Collect errors from exec_results
        errors: List[str] = []
        for er in record.exec_results:
            if not er.success:
                errors.append(er.error_type.value)
        for lr in record.llm_responses:
            if not lr.success and lr.error_message:
                errors.append(ErrorType.UNKNOWN.value)

        if not errors:
            return ErrorType.NONE.value

        # Return modal error type
        return max(set(errors), key=errors.count)

    # ------------------------------------------------------------------
    # Consistency / Variance
    # ------------------------------------------------------------------

    def _compute_sql_variance(self, record: QueryRecord) -> float:
        """
        Fraction of unique SQL outputs across runs.
        0.0 = perfectly consistent, 1.0 = all different.
        """
        sqls = [
            self._normalizer.normalize(r.generated_sql)
            for r in record.llm_responses if r.success
        ]
        if len(sqls) <= 1:
            return 0.0
        unique_ratio = (len(set(sqls)) - 1) / (len(sqls) - 1)
        return round(unique_ratio, 4)

    # ------------------------------------------------------------------
    # Cost
    # ------------------------------------------------------------------

    def _compute_avg_latency(self, record: QueryRecord) -> float:
        latencies = [r.latency_seconds for r in record.llm_responses]
        return mean(latencies) if latencies else 0.0

    def _compute_avg_tokens(self, record: QueryRecord) -> float:
        tokens = [r.total_tokens for r in record.llm_responses]
        return mean(tokens) if tokens else 0.0

    # ------------------------------------------------------------------
    # Aggregate Summary
    # ------------------------------------------------------------------

    def compute_summary(self, records: List[QueryRecord]) -> Dict:
        """
        Compute experiment-level summary metrics from all evaluated records.

        Parameters
        ----------
        records:
            List of fully evaluated :class:`QueryRecord` instances.

        Returns
        -------
        dict of aggregate metrics.
        """
        total = len(records)
        if total == 0:
            return {}

        exact_matches = sum(1 for r in records if r.exact_match)
        exec_correct  = sum(1 for r in records if r.execution_correct)
        successes     = sum(1 for r in records if r.success_rate == 1.0)
        latencies     = [r.avg_latency for r in records]
        tokens_list   = [r.avg_tokens for r in records]

        # Accuracy by complexity
        by_complexity: Dict[str, Dict] = {}
        for rec in records:
            c = rec.complexity
            if c not in by_complexity:
                by_complexity[c] = {"total": 0, "correct": 0}
            by_complexity[c]["total"] += 1
            if rec.is_correct:
                by_complexity[c]["correct"] += 1

        accuracy_by_complexity = {
            c: round(v["correct"] / v["total"] * 100, 2)
            for c, v in by_complexity.items()
        }

        # Error distribution
        error_dist: Dict[str, int] = {}
        for rec in records:
            et = rec.error_type
            error_dist[et] = error_dist.get(et, 0) + 1

        return {
            "total_queries": total,
            "exact_match_accuracy_pct": round(exact_matches / total * 100, 2),
            "execution_accuracy_pct":   round(exec_correct  / total * 100, 2),
            "reliability_pct":          round(successes      / total * 100, 2),
            "avg_latency_seconds":      round(mean(latencies), 4),
            "avg_tokens_per_query":     round(mean(tokens_list), 2),
            "total_retries":            sum(r.retry_count for r in records),
            "accuracy_by_complexity":   accuracy_by_complexity,
            "error_distribution":       error_dist,
            "sql_variance_mean":        round(mean(r.sql_variance for r in records), 4),
            "latency_std_dev":          round(stdev(latencies) if len(latencies) > 1 else 0.0, 4),
        }
