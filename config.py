"""
config.py — Centralised default configuration and environment loading.
Import this anywhere to get a ready-to-use ExperimentConfig.
"""

from __future__ import annotations

import os
from pipeline.runner import ExperimentConfig


def load_config_from_env() -> ExperimentConfig:
    """
    Build an ExperimentConfig from environment variables.
    Falls back to sane defaults for every field.

    Environment Variables
    ---------------------
    MISTRAL_API_KEY     — Mistral API key (required for backend='api')
    MISTRAL_BACKEND     — 'api' | 'ollama' | 'mock'   (default: mock)
    MISTRAL_MODEL       — model name                   (default: mistral)
    MISTRAL_TEMPERATURE — float 0–1                    (default: 0.0)
    MISTRAL_SEED        — integer                      (default: 42)
    EVAL_RUNS           — consistency runs             (default: 3)
    EVAL_PROMPT_MODE    — 'zero_shot' | 'few_shot'     (default: zero_shot)
    EVAL_OUTPUT_DIR     — output directory             (default: results)
    EVAL_LOG_LEVEL      — DEBUG|INFO|WARNING|ERROR     (default: INFO)
    """
    return ExperimentConfig(
        model_name=os.getenv("MISTRAL_MODEL", "mistral"),
        backend=os.getenv("MISTRAL_BACKEND", "mock"),
        api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=float(os.getenv("MISTRAL_TEMPERATURE", "0.0")),
        seed=int(os.getenv("MISTRAL_SEED", "42")),
        max_retries=int(os.getenv("MISTRAL_MAX_RETRIES", "2")),
        consistency_runs=int(os.getenv("EVAL_RUNS", "3")),
        prompt_mode=os.getenv("EVAL_PROMPT_MODE", "zero_shot"),
        output_dir=os.getenv("EVAL_OUTPUT_DIR", "results"),
        log_level=os.getenv("EVAL_LOG_LEVEL", "INFO"),
        dataset_path=os.getenv("EVAL_DATASET", "data/eval_dataset.json"),
        db_path=os.getenv("EVAL_DB", "data/research.db"),
    )


# Default config singleton
DEFAULT_CONFIG = load_config_from_env()
