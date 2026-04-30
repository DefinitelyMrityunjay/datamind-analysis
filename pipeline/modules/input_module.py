"""
Module 1: Input Module
Handles natural language query ingestion, schema attachment,
and prompt template rendering (zero-shot / few-shot).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class SchemaContext:
    """Represents the database schema passed to the LLM as context."""
    tables: Dict[str, List[str]]          # {table_name: [col1, col2, ...]}
    relationships: List[str] = field(default_factory=list)   # FK hints
    db_type: str = "SQLite"

    def to_text(self) -> str:
        """Serialize schema to a compact, LLM-friendly string."""
        lines = [f"Database: {self.db_type}"]
        for table, cols in self.tables.items():
            lines.append(f"Table `{table}`: {', '.join(cols)}")
        if self.relationships:
            lines.append("Relationships:")
            for rel in self.relationships:
                lines.append(f"  - {rel}")
        return "\n".join(lines)


@dataclass
class EvaluationEntry:
    """Single entry from the evaluation dataset."""
    query_id: str
    input_query: str
    expected_sql: str
    complexity: str          # simple | aggregation | joins | complex | edge_case
    tags: List[str] = field(default_factory=list)


@dataclass
class PreparedPrompt:
    """A fully assembled prompt ready for LLM consumption."""
    query_id: str
    input_query: str
    expected_sql: str
    complexity: str
    tags: List[str]
    prompt_text: str
    prompt_version: str
    prompt_mode: str         # zero_shot | few_shot


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

PROMPT_REGISTRY: Dict[str, Dict[str, str]] = {
    "v1.0": {
        "zero_shot": (
            "You are an expert SQL assistant. Given the database schema and a "
            "natural language question, generate a single valid SQL query.\n\n"
            "### Schema\n{schema}\n\n"
            "### Question\n{question}\n\n"
            "Respond ONLY with a JSON object in this exact format (no markdown, no extra text):\n"
            '{{ "sql": "<your SQL query here>", "confidence": <float between 0 and 1> }}'
        ),
        "few_shot": (
            "You are an expert SQL assistant. Given the database schema and a "
            "natural language question, generate a single valid SQL query.\n\n"
            "### Schema\n{schema}\n\n"
            "### Examples\n{examples}\n\n"
            "### Question\n{question}\n\n"
            "Respond ONLY with a JSON object in this exact format (no markdown, no extra text):\n"
            '{{ "sql": "<your SQL query here>", "confidence": <float between 0 and 1> }}'
        ),
    }
}

FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
    {
        "question": "How many employees are in the company?",
        "sql": "SELECT COUNT(*) FROM employees;",
    },
    {
        "question": "List the top 5 products by total sales revenue.",
        "sql": (
            "SELECT p.product_name, SUM(oi.quantity * oi.unit_price) AS revenue "
            "FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            "GROUP BY p.product_name "
            "ORDER BY revenue DESC "
            "LIMIT 5;"
        ),
    },
    {
        "question": "Find all orders placed in 2024 that have not been shipped.",
        "sql": (
            "SELECT * FROM orders "
            "WHERE STRFTIME('%Y', order_date) = '2024' "
            "AND status != 'Shipped';"
        ),
    },
]


def _format_few_shot_examples(examples: List[Dict[str, str]]) -> str:
    """Format few-shot examples into a readable block."""
    blocks = []
    for i, ex in enumerate(examples, 1):
        blocks.append(
            f"Example {i}:\n"
            f"  Question: {ex['question']}\n"
            f"  SQL: {ex['sql']}"
        )
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Input Module
# ---------------------------------------------------------------------------

class InputModule:
    """
    Prepares natural language queries for LLM consumption.

    Responsibilities
    ----------------
    * Load and validate the evaluation dataset.
    * Attach schema context to every query.
    * Render the appropriate prompt template (zero-shot / few-shot).
    * Track prompt versioning for reproducibility.
    """

    def __init__(
        self,
        schema: SchemaContext,
        prompt_version: str = "v1.0",
        prompt_mode: str = "zero_shot",
        few_shot_examples: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        """
        Parameters
        ----------
        schema:
            Database schema context.
        prompt_version:
            Version key into PROMPT_REGISTRY.
        prompt_mode:
            ``'zero_shot'`` or ``'few_shot'``.
        few_shot_examples:
            Custom few-shot examples; falls back to built-in defaults when None.
        """
        if prompt_version not in PROMPT_REGISTRY:
            raise ValueError(
                f"Unknown prompt version '{prompt_version}'. "
                f"Available: {list(PROMPT_REGISTRY)}"
            )
        if prompt_mode not in ("zero_shot", "few_shot"):
            raise ValueError("prompt_mode must be 'zero_shot' or 'few_shot'.")

        self.schema = schema
        self.prompt_version = prompt_version
        self.prompt_mode = prompt_mode
        self.few_shot_examples = few_shot_examples or FEW_SHOT_EXAMPLES

        self._template: str = PROMPT_REGISTRY[prompt_version][prompt_mode]
        logger.info(
            "InputModule initialized | version=%s mode=%s",
            prompt_version,
            prompt_mode,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_dataset(self, dataset_path: str | Path) -> List[EvaluationEntry]:
        """
        Load and validate the evaluation dataset from a JSON file.

        Parameters
        ----------
        dataset_path:
            Path to a JSON file containing a list of evaluation entries.

        Returns
        -------
        List of :class:`EvaluationEntry` objects.
        """
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        with open(path, "r", encoding="utf-8") as fh:
            raw: List[Dict[str, Any]] = json.load(fh)

        entries: List[EvaluationEntry] = []
        for idx, item in enumerate(raw):
            try:
                entry = EvaluationEntry(
                    query_id=item.get("query_id", f"Q{idx + 1:03d}"),
                    input_query=item["query"],
                    expected_sql=item["expected_sql"],
                    complexity=item.get("complexity", "unknown"),
                    tags=item.get("tags", []),
                )
                entries.append(entry)
            except KeyError as exc:
                logger.warning("Skipping malformed entry %d: missing key %s", idx, exc)

        logger.info("Loaded %d evaluation entries from %s", len(entries), path)
        return entries

    def prepare_prompt(self, entry: EvaluationEntry) -> PreparedPrompt:
        """
        Build a fully rendered prompt for a single evaluation entry.

        Parameters
        ----------
        entry:
            An :class:`EvaluationEntry` to prepare.

        Returns
        -------
        A :class:`PreparedPrompt` ready for LLM submission.
        """
        schema_text = self.schema.to_text()

        if self.prompt_mode == "few_shot":
            examples_text = _format_few_shot_examples(self.few_shot_examples)
            prompt_text = self._template.format(
                schema=schema_text,
                question=entry.input_query,
                examples=examples_text,
            )
        else:
            prompt_text = self._template.format(
                schema=schema_text,
                question=entry.input_query,
            )

        return PreparedPrompt(
            query_id=entry.query_id,
            input_query=entry.input_query,
            expected_sql=entry.expected_sql,
            complexity=entry.complexity,
            tags=entry.tags,
            prompt_text=prompt_text,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
        )

    def prepare_all(self, entries: List[EvaluationEntry]) -> List[PreparedPrompt]:
        """Batch-prepare prompts for a list of evaluation entries."""
        return [self.prepare_prompt(e) for e in entries]
