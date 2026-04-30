"""
tests/test_input_module.py — Unit tests for Module 1: Input Module.
"""
import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.modules.input_module import (
    EvaluationEntry,
    InputModule,
    SchemaContext,
)


@pytest.fixture
def schema():
    return SchemaContext(
        tables={
            "employees": ["emp_id", "name", "salary", "dept_id"],
            "departments": ["dept_id", "name", "location"],
        },
        relationships=["employees.dept_id → departments.dept_id"],
    )


@pytest.fixture
def sample_dataset(tmp_path):
    data = [
        {
            "query_id": "Q001",
            "query": "How many employees are there?",
            "expected_sql": "SELECT COUNT(*) FROM employees;",
            "complexity": "simple",
            "tags": ["count"],
        },
        {
            "query_id": "Q002",
            "query": "What is the average salary?",
            "expected_sql": "SELECT AVG(salary) FROM employees;",
            "complexity": "aggregation",
            "tags": ["avg", "salary"],
        },
    ]
    p = tmp_path / "test_dataset.json"
    p.write_text(json.dumps(data))
    return str(p)


class TestSchemaContext:
    def test_to_text_includes_table_names(self, schema):
        text = schema.to_text()
        assert "employees" in text
        assert "departments" in text

    def test_to_text_includes_columns(self, schema):
        text = schema.to_text()
        assert "emp_id" in text
        assert "salary" in text

    def test_to_text_includes_relationships(self, schema):
        text = schema.to_text()
        assert "dept_id" in text


class TestInputModule:
    def test_zero_shot_init(self, schema):
        mod = InputModule(schema=schema, prompt_mode="zero_shot")
        assert mod.prompt_mode == "zero_shot"

    def test_few_shot_init(self, schema):
        mod = InputModule(schema=schema, prompt_mode="few_shot")
        assert mod.prompt_mode == "few_shot"

    def test_invalid_mode_raises(self, schema):
        with pytest.raises(ValueError, match="prompt_mode"):
            InputModule(schema=schema, prompt_mode="invalid")

    def test_invalid_version_raises(self, schema):
        with pytest.raises(ValueError, match="prompt version"):
            InputModule(schema=schema, prompt_version="v99.0")

    def test_load_dataset(self, schema, sample_dataset):
        mod = InputModule(schema=schema)
        entries = mod.load_dataset(sample_dataset)
        assert len(entries) == 2
        assert entries[0].query_id == "Q001"
        assert entries[1].complexity == "aggregation"

    def test_load_missing_file_raises(self, schema):
        mod = InputModule(schema=schema)
        with pytest.raises(FileNotFoundError):
            mod.load_dataset("/nonexistent/path.json")

    def test_prepare_prompt_contains_question(self, schema, sample_dataset):
        mod = InputModule(schema=schema)
        entries = mod.load_dataset(sample_dataset)
        prompt = mod.prepare_prompt(entries[0])
        assert "How many employees" in prompt.prompt_text

    def test_prepare_prompt_contains_schema(self, schema, sample_dataset):
        mod = InputModule(schema=schema)
        entries = mod.load_dataset(sample_dataset)
        prompt = mod.prepare_prompt(entries[0])
        assert "employees" in prompt.prompt_text

    def test_prepare_prompt_version_tracked(self, schema, sample_dataset):
        mod = InputModule(schema=schema, prompt_version="v1.0")
        entries = mod.load_dataset(sample_dataset)
        prompt = mod.prepare_prompt(entries[0])
        assert prompt.prompt_version == "v1.0"

    def test_prepare_all_returns_correct_count(self, schema, sample_dataset):
        mod = InputModule(schema=schema)
        entries = mod.load_dataset(sample_dataset)
        prompts = mod.prepare_all(entries)
        assert len(prompts) == 2

    def test_few_shot_prompt_contains_examples(self, schema, sample_dataset):
        mod = InputModule(schema=schema, prompt_mode="few_shot")
        entries = mod.load_dataset(sample_dataset)
        prompt = mod.prepare_prompt(entries[0])
        assert "Example" in prompt.prompt_text
