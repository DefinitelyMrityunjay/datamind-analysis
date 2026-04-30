"""
Pipeline Runner — Orchestrates all 5 modules end-to-end.
Handles the full evaluation loop: load → prompt → generate → execute → evaluate → store.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from pipeline.modules.evaluation_module import EvaluationModule, QueryRecord
from pipeline.modules.execution_module import ExecutionModule
from pipeline.modules.input_module import InputModule, SchemaContext
from pipeline.modules.llm_module import LLMConfig, LLMModule
from pipeline.modules.storage_module import StorageModule, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Experiment Configuration
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """
    Top-level configuration for a single evaluation experiment.
    All paths are resolved relative to the project root.
    """
    # Dataset
    dataset_path: str = "data/eval_dataset.json"
    db_path: str = "data/research.db"

    # Model
    model_name: str = "mistral"
    backend: str = "mock"           # 'api' | 'ollama' | 'mock'
    api_key: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 42
    max_retries: int = 2

    # Prompt
    prompt_version: str = "v1.0"
    prompt_mode: str = "zero_shot"  # 'zero_shot' | 'few_shot'

    # Evaluation
    consistency_runs: int = 3

    # Output
    output_dir: str = "results"
    log_dir: str = "logs"
    log_level: str = "INFO"

    # Experiment metadata
    experiment_id: Optional[str] = None
    query_ids: List[str] = field(default_factory=list)   # empty = run all


# ---------------------------------------------------------------------------
# Pipeline Runner
# ---------------------------------------------------------------------------

class PipelineRunner:
    """
    Orchestrates the full 5-module evaluation pipeline.

    Flow
    ----
    1. InputModule  → load dataset, render prompts
    2. LLMModule    → generate SQL (with retry)
    3. ExecutionModule → run SQL + reference SQL
    4. EvaluationModule → compute metrics
    5. StorageModule → persist results
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

        # Deterministic seed
        random.seed(config.seed)

        # Setup logging first
        setup_logging(
            log_level=config.log_level,
            log_dir=config.log_dir,
            experiment_id=config.experiment_id,
        )
        logger.info("=" * 60)
        logger.info("PipelineRunner starting | experiment_id=%s", config.experiment_id)
        logger.info("Model=%s backend=%s runs=%d", config.model_name, config.backend, config.consistency_runs)
        logger.info("=" * 60)

        # Build schema context (matches the seeded SQLite DB)
        schema = SchemaContext(
            tables={
                "departments": ["dept_id", "name", "location"],
                "employees":   ["emp_id", "name", "dept_id", "salary", "hire_date", "status"],
                "products":    ["product_id", "product_name", "category", "unit_price", "stock"],
                "orders":      ["order_id", "emp_id", "order_date", "status", "total"],
                "order_items": ["item_id", "order_id", "product_id", "quantity", "unit_price"],
                "sales":       ["sale_id", "product_id", "emp_id", "sale_date", "amount", "region"],
            },
            relationships=[
                "employees.dept_id → departments.dept_id",
                "orders.emp_id → employees.emp_id",
                "order_items.order_id → orders.order_id",
                "order_items.product_id → products.product_id",
                "sales.product_id → products.product_id",
                "sales.emp_id → employees.emp_id",
            ],
            db_type="SQLite",
        )

        # Initialise modules
        self._input_mod = InputModule(
            schema=schema,
            prompt_version=config.prompt_version,
            prompt_mode=config.prompt_mode,
        )
        self._llm_mod = LLMModule(
            LLMConfig(
                model_name=config.model_name,
                backend=config.backend,
                api_key=config.api_key,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                seed=config.seed,
                max_retries=config.max_retries,
            )
        )
        self._exec_mod = ExecutionModule(db_path=config.db_path)
        self._eval_mod = EvaluationModule(consistency_runs=config.consistency_runs)
        self._store_mod = StorageModule(
            output_dir=config.output_dir,
            experiment_id=config.experiment_id,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """
        Execute the full evaluation pipeline.

        Returns
        -------
        dict
            Aggregate summary metrics.
        """
        # 1. Load dataset
        entries = self._input_mod.load_dataset(self.config.dataset_path)
        if self.config.query_ids:
            entries = [e for e in entries if e.query_id in self.config.query_ids]
            logger.info("Filtered to %d queries by query_ids", len(entries))

        logger.info("Running evaluation on %d queries × %d runs", len(entries), self.config.consistency_runs)

        records: List[QueryRecord] = []

        for i, entry in enumerate(entries, 1):
            logger.info("[%d/%d] Processing %s (%s)", i, len(entries), entry.query_id, entry.complexity)

            # Build initial record
            prompt = self._input_mod.prepare_prompt(entry)
            record = QueryRecord(
                query_id=entry.query_id,
                input_query=entry.input_query,
                expected_sql=entry.expected_sql,
                complexity=entry.complexity,
                tags=entry.tags,
                prompt_version=prompt.prompt_version,
                prompt_mode=prompt.prompt_mode,
            )

            # 2. Execute ground-truth SQL once for reference
            record.ref_result = self._exec_mod.execute_reference(
                entry.query_id, entry.expected_sql
            )

            # 3. LLM generation + execution for each consistency run
            for run in range(self.config.consistency_runs):
                llm_resp = self._llm_mod.generate(prompt)
                record.llm_responses.append(llm_resp)

                if llm_resp.success and llm_resp.generated_sql:
                    exec_result = self._exec_mod.execute(
                        f"{entry.query_id}_run{run + 1}",
                        llm_resp.generated_sql,
                    )
                else:
                    from pipeline.modules.execution_module import ExecutionResult, ErrorType
                    exec_result = ExecutionResult(
                        query_id=f"{entry.query_id}_run{run + 1}",
                        generated_sql="",
                        success=False,
                        error_type=ErrorType.UNKNOWN,
                        error_message=llm_resp.error_message or "LLM generation failed",
                    )
                record.exec_results.append(exec_result)

            # 4. Evaluate
            record = self._eval_mod.evaluate(record)
            records.append(record)

        # 5. Aggregate + store
        summary = self._eval_mod.compute_summary(records)
        self._store_mod.save_all(records, summary)

        self._print_summary(summary)
        return summary

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    @staticmethod
    def _print_summary(summary: dict) -> None:
        """Print a clean summary table to stdout."""
        sep = "─" * 55
        print(f"\n{'═' * 55}")
        print(f"  EVALUATION SUMMARY")
        print(f"{'═' * 55}")
        print(f"  Total Queries          : {summary.get('total_queries', 0)}")
        print(f"  Exact Match Accuracy   : {summary.get('exact_match_accuracy_pct', 0):.2f}%")
        print(f"  Execution Accuracy     : {summary.get('execution_accuracy_pct', 0):.2f}%")
        print(f"  Reliability            : {summary.get('reliability_pct', 0):.2f}%")
        print(f"  Avg Latency            : {summary.get('avg_latency_seconds', 0):.3f}s")
        print(f"  Avg Tokens / Query     : {summary.get('avg_tokens_per_query', 0):.1f}")
        print(f"  Total Retries          : {summary.get('total_retries', 0)}")
        print(f"  SQL Variance (mean)    : {summary.get('sql_variance_mean', 0):.4f}")
        print(sep)
        print("  Accuracy by Complexity:")
        for c, acc in summary.get("accuracy_by_complexity", {}).items():
            print(f"    {c:<20}: {acc:.2f}%")
        print(sep)
        print("  Error Distribution:")
        for etype, count in summary.get("error_distribution", {}).items():
            print(f"    {etype:<20}: {count}")
        print(f"{'═' * 55}\n")
