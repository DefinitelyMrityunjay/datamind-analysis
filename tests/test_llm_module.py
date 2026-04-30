"""
tests/test_llm_module.py — Unit tests for Module 2: LLM Module.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.modules.llm_module import LLMConfig, LLMModule, OutputParser


class TestOutputParser:
    def test_parse_clean_json(self):
        raw = '{"sql": "SELECT COUNT(*) FROM employees;", "confidence": 0.95}'
        result = OutputParser.parse(raw)
        assert result["sql"] == "SELECT COUNT(*) FROM employees;"
        assert result["confidence"] == 0.95

    def test_parse_with_markdown_fence(self):
        raw = '```json\n{"sql": "SELECT * FROM orders;", "confidence": 0.8}\n```'
        result = OutputParser.parse(raw)
        assert "SELECT" in result["sql"]

    def test_confidence_clamped_to_range(self):
        raw = '{"sql": "SELECT 1;", "confidence": 1.5}'
        result = OutputParser.parse(raw)
        assert result["confidence"] <= 1.0

    def test_confidence_defaults_when_missing(self):
        raw = '{"sql": "SELECT 1;"}'
        result = OutputParser.parse(raw)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_empty_sql_raises(self):
        raw = '{"sql": "", "confidence": 0.9}'
        with pytest.raises(ValueError):
            OutputParser.parse(raw)

    def test_invalid_json_raises(self):
        raw = "This is not JSON at all."
        with pytest.raises(ValueError):
            OutputParser.parse(raw)


class TestMockBackend:
    def setup_method(self):
        self.config = LLMConfig(backend="mock", seed=42)
        self.module = LLMModule(self.config)

    def _make_prompt(self, qid, text):
        from pipeline.modules.input_module import PreparedPrompt
        return PreparedPrompt(
            query_id=qid,
            input_query=text,
            expected_sql="",
            complexity="simple",
            tags=[],
            prompt_text=text,
            prompt_version="v1.0",
            prompt_mode="zero_shot",
        )

    def test_mock_returns_success(self):
        prompt = self._make_prompt("Q001", "How many employees count?")
        resp = self.module.generate(prompt)
        assert resp.success is True
        assert resp.generated_sql != ""

    def test_mock_returns_correct_query_id(self):
        prompt = self._make_prompt("Q007", "average salary of employees")
        resp = self.module.generate(prompt)
        assert resp.query_id == "Q007"

    def test_mock_tracks_model_name(self):
        config = LLMConfig(backend="mock", model_name="test-model")
        mod = LLMModule(config)
        prompt = self._make_prompt("Q001", "count employees")
        resp = mod.generate(prompt)
        assert resp.model_name == "test-model"

    def test_mock_zero_retries_on_success(self):
        prompt = self._make_prompt("Q001", "count employees")
        resp = self.module.generate(prompt)
        assert resp.retry_count == 0

    def test_mock_latency_is_positive(self):
        prompt = self._make_prompt("Q001", "count employees")
        resp = self.module.generate(prompt)
        assert resp.latency_seconds >= 0

    def test_unknown_backend_raises(self):
        config = LLMConfig(backend="nonexistent")
        with pytest.raises(ValueError, match="Unknown backend"):
            LLMModule(config)
