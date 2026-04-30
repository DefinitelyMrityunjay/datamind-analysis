"""
conftest.py — Shared pytest fixtures for the evaluation pipeline test suite.
"""
import sys
from pathlib import Path

# Make project root importable in all tests
sys.path.insert(0, str(Path(__file__).resolve().parent))
