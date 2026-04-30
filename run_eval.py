#!/usr/bin/env python3
"""
run_eval.py — CLI entry point for the LLM Data Analysis Evaluation Pipeline.

Usage
-----
    python run_eval.py --model mistral --runs 3
    python run_eval.py --model mistral --backend ollama --mode few_shot
    python run_eval.py --backend mock --runs 1 --query-ids Q001 Q002 Q005

Research Paper: Evaluating Reliability, Cost, and Accuracy of LLMs in
               Automated Data Analysis Systems
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on sys.path when run directly
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.runner import ExperimentConfig, PipelineRunner


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_eval",
        description=(
            "LLM SQL Evaluation Pipeline — "
            "Evaluating Reliability, Cost, and Accuracy of LLMs in "
            "Automated Data Analysis Systems"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--model", "-m",
        default="mistral",
        metavar="NAME",
        help="LLM model name (e.g. mistral, mistral-small, mistral-large).",
    )
    model_group.add_argument(
        "--backend", "-b",
        choices=["api", "ollama", "mock"],
        default="mock",
        help="Inference backend.",
    )
    model_group.add_argument(
        "--api-key",
        default=os.getenv("MISTRAL_API_KEY"),
        metavar="KEY",
        help="Mistral API key (or set MISTRAL_API_KEY env var).",
    )
    model_group.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0 = deterministic).",
    )
    model_group.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens for each LLM response.",
    )
    model_group.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum retry attempts on LLM failure.",
    )

    # Prompt
    prompt_group = parser.add_argument_group("Prompt")
    prompt_group.add_argument(
        "--mode",
        choices=["zero_shot", "few_shot"],
        default="zero_shot",
        dest="prompt_mode",
        help="Prompt strategy.",
    )
    prompt_group.add_argument(
        "--prompt-version",
        default="v1.0",
        help="Prompt template version from the registry.",
    )

    # Evaluation
    eval_group = parser.add_argument_group("Evaluation")
    eval_group.add_argument(
        "--runs", "-r",
        type=int,
        default=3,
        dest="consistency_runs",
        help="Consistency runs per query (for variance measurement).",
    )
    eval_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    eval_group.add_argument(
        "--query-ids",
        nargs="+",
        default=[],
        metavar="QID",
        help="Run only specific query IDs (e.g. Q001 Q003). Empty = all.",
    )

    # Data & Output
    io_group = parser.add_argument_group("Data & Output")
    io_group.add_argument(
        "--dataset",
        default="data/eval_dataset.json",
        metavar="PATH",
        help="Path to the evaluation dataset JSON.",
    )
    io_group.add_argument(
        "--db",
        default="data/research.db",
        metavar="PATH",
        help="Path to the SQLite database.",
    )
    io_group.add_argument(
        "--output-dir",
        default="results",
        metavar="DIR",
        help="Directory for CSV/JSON output files.",
    )
    io_group.add_argument(
        "--log-dir",
        default="logs",
        metavar="DIR",
        help="Directory for log files.",
    )
    io_group.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity.",
    )
    io_group.add_argument(
        "--experiment-id",
        default=None,
        metavar="ID",
        help="Unique experiment identifier. Auto-generated if omitted.",
    )

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # Auto-generate experiment ID if not supplied
    if args.experiment_id is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        args.experiment_id = f"{args.model}_{args.backend}_{ts}"

    print(f"\n{'═' * 55}")
    print(f"  LLM SQL Evaluation Pipeline")
    print(f"{'═' * 55}")
    print(f"  Experiment : {args.experiment_id}")
    print(f"  Model      : {args.model} ({args.backend})")
    print(f"  Mode       : {args.prompt_mode}")
    print(f"  Runs       : {args.consistency_runs}")
    print(f"  Seed       : {args.seed}")
    print(f"{'═' * 55}\n")

    config = ExperimentConfig(
        dataset_path=args.dataset,
        db_path=args.db,
        model_name=args.model,
        backend=args.backend,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        max_retries=args.max_retries,
        prompt_version=args.prompt_version,
        prompt_mode=args.prompt_mode,
        consistency_runs=args.consistency_runs,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        log_level=args.log_level,
        experiment_id=args.experiment_id,
        query_ids=args.query_ids,
    )

    runner = PipelineRunner(config)
    summary = runner.run()

    # Exit code: 0 if execution accuracy >= 50%, else 1 (for CI integration)
    exec_acc = summary.get("execution_accuracy_pct", 0)
    return 0 if exec_acc >= 50 else 1


if __name__ == "__main__":
    sys.exit(main())
