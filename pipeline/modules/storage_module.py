"""
Module 5: Logging + Storage Module
Persists all evaluation records and aggregate metrics to CSV and JSON.
Also configures structured console/file logging for the pipeline.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.modules.evaluation_module import QueryRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logger Setup
# ---------------------------------------------------------------------------

def setup_logging(
    log_level: str = "INFO",
    log_dir: Optional[str | Path] = None,
    experiment_id: Optional[str] = None,
) -> None:
    """
    Configure pipeline-wide structured logging.

    Parameters
    ----------
    log_level:
        Root logger level (DEBUG, INFO, WARNING, ERROR).
    log_dir:
        Directory to write log files; console-only if None.
    experiment_id:
        Appended to the log filename for easy identification.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%dT%H:%M:%S"

    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        suffix = f"_{experiment_id}" if experiment_id else ""
        file_handler = logging.FileHandler(
            log_path / f"pipeline_{ts}{suffix}.log", encoding="utf-8"
        )
        handlers.append(file_handler)

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers, force=True)
    logger.info("Logging initialized | level=%s", log_level)


# ---------------------------------------------------------------------------
# CSV / JSON field definitions
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "query_id",
    "input_query",
    "generated_sql",
    "expected_sql",
    "exact_match",
    "execution_correct",
    "correct",
    "complexity",
    "tags",
    "error_type",
    "success_rate",
    "retry_count",
    "avg_latency_seconds",
    "avg_tokens",
    "sql_variance",
    "prompt_version",
    "prompt_mode",
    "model_name",
    "runs",
]


# ---------------------------------------------------------------------------
# Storage Module
# ---------------------------------------------------------------------------

class StorageModule:
    """
    Module 5: Logging + Storage.

    Serializes evaluation records to:
    - ``results.csv`` — per-query flat record
    - ``metrics.json`` — aggregate summary + per-query breakdown
    - ``raw_responses.jsonl`` — full LLM responses for auditing
    """

    def __init__(
        self,
        output_dir: str | Path,
        experiment_id: Optional[str] = None,
    ) -> None:
        """
        Parameters
        ----------
        output_dir:
            Directory where all output files are written.
        experiment_id:
            Optional tag appended to filenames for multi-run tracking.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_id = experiment_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        self.csv_path     = self.output_dir / "results.csv"
        self.metrics_path = self.output_dir / "metrics.json"
        self.raw_path     = self.output_dir / "raw_responses.jsonl"

        logger.info(
            "StorageModule ready | dir=%s id=%s",
            self.output_dir, self.experiment_id,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_records(self, records: List[QueryRecord]) -> None:
        """Write all query records to ``results.csv``."""
        rows = [self._record_to_row(r) for r in records]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Saved %d records → %s", len(rows), self.csv_path)

    def save_metrics(self, summary: Dict[str, Any], records: List[QueryRecord]) -> None:
        """Write aggregate summary + per-query breakdown to ``metrics.json``."""
        payload = {
            "experiment_id": self.experiment_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "per_query": [self._record_to_dict(r) for r in records],
        }
        with open(self.metrics_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        logger.info("Saved metrics → %s", self.metrics_path)

    def save_raw_responses(self, records: List[QueryRecord]) -> None:
        """Append raw LLM responses as JSONL for full audit trail."""
        with open(self.raw_path, "w", encoding="utf-8") as fh:
            for rec in records:
                for run_idx, llm_resp in enumerate(rec.llm_responses):
                    line = {
                        "query_id":      rec.query_id,
                        "run":           run_idx + 1,
                        "generated_sql": llm_resp.generated_sql,
                        "confidence":    llm_resp.confidence,
                        "raw_response":  llm_resp.raw_response,
                        "latency":       llm_resp.latency_seconds,
                        "tokens":        llm_resp.total_tokens,
                        "success":       llm_resp.success,
                        "error":         llm_resp.error_message,
                    }
                    fh.write(json.dumps(line) + "\n")
        logger.info("Saved raw responses → %s", self.raw_path)

    def save_all(self, records: List[QueryRecord], summary: Dict[str, Any]) -> None:
        """Convenience: save records, metrics, and raw responses in one call."""
        self.save_records(records)
        self.save_metrics(summary, records)
        self.save_raw_responses(records)
        logger.info("All outputs saved to %s", self.output_dir)

    # ------------------------------------------------------------------
    # Serializers
    # ------------------------------------------------------------------

    def _record_to_row(self, record: QueryRecord) -> Dict[str, Any]:
        """Flatten a QueryRecord into a CSV-compatible dict."""
        # Best generated SQL = first successful run, else first run
        best_sql = ""
        for lr in record.llm_responses:
            if lr.success:
                best_sql = lr.generated_sql
                break
        if not best_sql and record.llm_responses:
            best_sql = record.llm_responses[0].generated_sql

        model_name = (
            record.llm_responses[0].model_name
            if record.llm_responses else "unknown"
        )
        return {
            "query_id":            record.query_id,
            "input_query":         record.input_query,
            "generated_sql":       best_sql,
            "expected_sql":        record.expected_sql,
            "exact_match":         record.exact_match,
            "execution_correct":   record.execution_correct,
            "correct":             record.is_correct,
            "complexity":          record.complexity,
            "tags":                "|".join(record.tags),
            "error_type":          record.error_type,
            "success_rate":        round(record.success_rate, 4),
            "retry_count":         record.retry_count,
            "avg_latency_seconds": round(record.avg_latency, 4),
            "avg_tokens":          round(record.avg_tokens, 2),
            "sql_variance":        record.sql_variance,
            "prompt_version":      record.prompt_version,
            "prompt_mode":         record.prompt_mode,
            "model_name":          model_name,
            "runs":                len(record.llm_responses),
        }

    def _record_to_dict(self, record: QueryRecord) -> Dict[str, Any]:
        """Full per-query dict for the JSON metrics file."""
        row = self._record_to_row(record)
        row["tags"] = record.tags   # keep as list in JSON
        return row
