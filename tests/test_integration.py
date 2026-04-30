"""
tests/test_integration.py — End-to-end integration test using the mock backend.
Runs the full pipeline on a small subset of queries and asserts output files exist.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.runner import ExperimentConfig, PipelineRunner


@pytest.fixture
def mock_config(tmp_path):
    dataset = Path(__file__).parent.parent / "data" / "eval_dataset.json"
    return ExperimentConfig(
        dataset_path=str(dataset),
        db_path=str(tmp_path / "test_integration.db"),
        model_name="mistral",
        backend="mock",
        temperature=0.0,
        seed=42,
        max_retries=1,
        prompt_version="v1.0",
        prompt_mode="zero_shot",
        consistency_runs=2,
        output_dir=str(tmp_path / "results"),
        log_dir=str(tmp_path / "logs"),
        log_level="WARNING",
        experiment_id="integration_test",
        query_ids=["Q001", "Q002", "Q008", "Q016"],   # 4 representative queries
    )


class TestPipelineIntegration:
    def test_pipeline_runs_without_error(self, mock_config):
        runner = PipelineRunner(mock_config)
        summary = runner.run()
        assert isinstance(summary, dict)

    def test_summary_has_required_keys(self, mock_config):
        runner = PipelineRunner(mock_config)
        summary = runner.run()
        required = [
            "total_queries",
            "exact_match_accuracy_pct",
            "execution_accuracy_pct",
            "reliability_pct",
            "avg_latency_seconds",
            "avg_tokens_per_query",
            "accuracy_by_complexity",
            "error_distribution",
        ]
        for key in required:
            assert key in summary, f"Missing key: {key}"

    def test_results_csv_created(self, mock_config):
        runner = PipelineRunner(mock_config)
        runner.run()
        csv_path = Path(mock_config.output_dir) / "results.csv"
        assert csv_path.exists()

    def test_metrics_json_created(self, mock_config):
        runner = PipelineRunner(mock_config)
        runner.run()
        json_path = Path(mock_config.output_dir) / "metrics.json"
        assert json_path.exists()

    def test_metrics_json_parseable(self, mock_config):
        runner = PipelineRunner(mock_config)
        runner.run()
        json_path = Path(mock_config.output_dir) / "metrics.json"
        with open(json_path) as f:
            data = json.load(f)
        assert "summary" in data
        assert "per_query" in data

    def test_raw_responses_jsonl_created(self, mock_config):
        runner = PipelineRunner(mock_config)
        runner.run()
        raw_path = Path(mock_config.output_dir) / "raw_responses.jsonl"
        assert raw_path.exists()

    def test_correct_number_of_queries_processed(self, mock_config):
        runner = PipelineRunner(mock_config)
        summary = runner.run()
        assert summary["total_queries"] == 4

    def test_results_csv_row_count(self, mock_config):
        runner = PipelineRunner(mock_config)
        runner.run()
        csv_path = Path(mock_config.output_dir) / "results.csv"
        lines = csv_path.read_text().strip().splitlines()
        # 1 header + 4 data rows
        assert len(lines) == 5

    def test_few_shot_pipeline(self, tmp_path):
        dataset = Path(__file__).parent.parent / "data" / "eval_dataset.json"
        config = ExperimentConfig(
            dataset_path=str(dataset),
            db_path=str(tmp_path / "few_shot.db"),
            backend="mock",
            prompt_mode="few_shot",
            consistency_runs=1,
            output_dir=str(tmp_path / "results_few"),
            log_dir=str(tmp_path / "logs_few"),
            log_level="WARNING",
            experiment_id="few_shot_test",
            query_ids=["Q001"],
        )
        runner = PipelineRunner(config)
        summary = runner.run()
        assert summary["total_queries"] == 1
