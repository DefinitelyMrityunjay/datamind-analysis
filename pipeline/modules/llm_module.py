"""
Module 2: LLM Generation Module
Handles Mistral model interactions: prompt submission, output parsing,
retry logic, token tracking, and backend swapping.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    """Structured output from a single LLM call."""
    query_id: str
    generated_sql: str
    confidence: float
    raw_response: str
    latency_seconds: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    retry_count: int
    success: bool
    error_message: Optional[str] = None
    model_name: str = "mistral"
    prompt_version: str = "v1.0"

    @property
    def total_latency_ms(self) -> float:
        return self.latency_seconds * 1000


@dataclass
class LLMConfig:
    """Configuration for the LLM generation module."""
    model_name: str = "mistral"
    temperature: float = 0.0        # 0 = deterministic
    max_tokens: int = 512
    top_p: float = 1.0
    max_retries: int = 2
    retry_delay_seconds: float = 2.0
    timeout_seconds: float = 60.0
    backend: str = "api"            # 'api' | 'ollama' | 'mock'
    api_key: Optional[str] = None
    api_base_url: str = "https://api.mistral.ai/v1"
    ollama_url: str = "http://localhost:11434"
    seed: Optional[int] = 42        # reproducibility


# ---------------------------------------------------------------------------
# Output Parser
# ---------------------------------------------------------------------------

class OutputParser:
    """Parses raw LLM text into structured (sql, confidence) output."""

    JSON_PATTERN = re.compile(r'\{[^{}]*"sql"\s*:[^{}]*\}', re.DOTALL)

    @classmethod
    def parse(cls, raw_text: str) -> Dict[str, Any]:
        """Extract {sql, confidence} JSON from raw LLM response."""
        cleaned = re.sub(r"```(?:json)?\s*", "", raw_text).strip().replace("```", "").strip()

        try:
            data = json.loads(cleaned)
            if "sql" in data:
                return cls._validate(data)
        except json.JSONDecodeError:
            pass

        match = cls.JSON_PATTERN.search(cleaned)
        if match:
            try:
                data = json.loads(match.group())
                if "sql" in data:
                    return cls._validate(data)
            except json.JSONDecodeError:
                pass

        sql_match = re.search(r'"sql"\s*:\s*"([^"]+)"', cleaned, re.DOTALL)
        if sql_match:
            return {"sql": sql_match.group(1).strip(), "confidence": 0.0}

        raise ValueError(f"Cannot extract SQL from response: {raw_text[:200]!r}")

    @staticmethod
    def _validate(data: Dict[str, Any]) -> Dict[str, Any]:
        sql = str(data.get("sql", "")).strip()
        if not sql:
            raise ValueError("Extracted SQL is empty.")
        try:
            confidence = float(data.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError):
            confidence = 0.5
        return {"sql": sql, "confidence": confidence}


# ---------------------------------------------------------------------------
# Backend Adapters
# ---------------------------------------------------------------------------

class MistralAPIBackend:
    """Calls the official Mistral REST API."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        try:
            from mistralai import Mistral
            self._client = Mistral(api_key=config.api_key)
            logger.info("MistralAPIBackend ready (model=%s)", config.model_name)
        except ImportError:
            raise ImportError("Install mistralai: pip install mistralai")

    def call(self, prompt: str) -> Tuple[str, int, int]:
        kwargs: Dict[str, Any] = dict(
            model=self.config.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
        )
        if self.config.seed is not None:
            kwargs["random_seed"] = self.config.seed

        response = self._client.chat.complete(**kwargs)
        content = response.choices[0].message.content or ""
        p_tokens = response.usage.prompt_tokens if response.usage else 0
        c_tokens = response.usage.completion_tokens if response.usage else 0
        return content, p_tokens, c_tokens


class OllamaBackend:
    """Calls a locally running Ollama instance."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        logger.info("OllamaBackend ready (model=%s)", config.model_name)

    def call(self, prompt: str) -> Tuple[str, int, int]:
        import requests
        payload = {
            "model": self.config.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "num_predict": self.config.max_tokens,
                **({"seed": self.config.seed} if self.config.seed is not None else {}),
            },
        }
        resp = requests.post(
            f"{self.config.ollama_url}/api/generate",
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", ""), data.get("prompt_eval_count", 0), data.get("eval_count", 0)


class MockBackend:
    """Deterministic mock for testing/CI — no network calls."""

    _RESPONSES = {
        "count":     '{"sql": "SELECT COUNT(*) FROM employees;", "confidence": 0.95}',
        "average":   '{"sql": "SELECT AVG(salary) FROM employees;", "confidence": 0.90}',
        "top":       '{"sql": "SELECT * FROM products ORDER BY sales DESC LIMIT 5;", "confidence": 0.88}',
        "join":      '{"sql": "SELECT e.name, d.name FROM employees e JOIN departments d ON e.dept_id = d.id;", "confidence": 0.85}',
        "group":     '{"sql": "SELECT dept_id, COUNT(*) FROM employees GROUP BY dept_id;", "confidence": 0.87}',
        "max":       '{"sql": "SELECT MAX(salary) FROM employees;", "confidence": 0.92}',
        "min":       '{"sql": "SELECT MIN(salary) FROM employees;", "confidence": 0.91}',
        "default":   '{"sql": "SELECT * FROM employees LIMIT 10;", "confidence": 0.70}',
    }

    def call(self, prompt: str) -> Tuple[str, int, int]:
        lower = prompt.lower()
        for kw, resp in self._RESPONSES.items():
            if kw in lower:
                return resp, len(prompt.split()), 30
        return self._RESPONSES["default"], len(prompt.split()), 25


# ---------------------------------------------------------------------------
# LLM Module
# ---------------------------------------------------------------------------

class LLMModule:
    """
    Module 2: LLM Generation.

    Wraps model backends with retry logic, output parsing, latency
    measurement, and token accounting. Backend is swappable via config.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.parser = OutputParser()
        self._backend = self._init_backend()
        logger.info(
            "LLMModule ready | backend=%s model=%s temp=%.2f seed=%s",
            config.backend, config.model_name, config.temperature, config.seed,
        )

    def _init_backend(self):
        b = self.config.backend.lower()
        if b == "api":
            return MistralAPIBackend(self.config)
        elif b == "ollama":
            return OllamaBackend(self.config)
        elif b == "mock":
            return MockBackend()
        raise ValueError(f"Unknown backend '{b}'. Use 'api', 'ollama', or 'mock'.")

    def generate(self, prompt) -> LLMResponse:
        """
        Generate SQL for a PreparedPrompt with automatic retry on failure.

        Parameters
        ----------
        prompt : PreparedPrompt
            Fully assembled prompt from InputModule.

        Returns
        -------
        LLMResponse
        """
        attempt = 0
        last_error: Optional[str] = None
        total_start = time.perf_counter()

        while attempt <= self.config.max_retries:
            try:
                t0 = time.perf_counter()
                raw_text, p_tok, c_tok = self._backend.call(prompt.prompt_text)
                latency = time.perf_counter() - t0
                parsed = self.parser.parse(raw_text)

                logger.debug(
                    "[%s] attempt=%d latency=%.3fs sql=%s",
                    prompt.query_id, attempt, latency, parsed["sql"][:60],
                )
                return LLMResponse(
                    query_id=prompt.query_id,
                    generated_sql=parsed["sql"],
                    confidence=parsed["confidence"],
                    raw_response=raw_text,
                    latency_seconds=latency,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=p_tok + c_tok,
                    retry_count=attempt,
                    success=True,
                    model_name=self.config.model_name,
                    prompt_version=getattr(prompt, "prompt_version", "v1.0"),
                )

            except Exception as exc:
                last_error = str(exc)
                attempt += 1
                if attempt <= self.config.max_retries:
                    logger.warning(
                        "[%s] Attempt %d failed (%s). Retrying in %.1fs…",
                        prompt.query_id, attempt, last_error, self.config.retry_delay_seconds,
                    )
                    time.sleep(self.config.retry_delay_seconds)

        total_latency = time.perf_counter() - total_start
        logger.error("[%s] All attempts exhausted. Error: %s", prompt.query_id, last_error)
        return LLMResponse(
            query_id=prompt.query_id,
            generated_sql="",
            confidence=0.0,
            raw_response="",
            latency_seconds=total_latency,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            retry_count=self.config.max_retries,
            success=False,
            error_message=last_error,
            model_name=self.config.model_name,
            prompt_version=getattr(prompt, "prompt_version", "unknown"),
        )
