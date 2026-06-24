"""Shared fixtures. Forces BEDROCK_OFFLINE + a throwaway store so the contract tests run
with NO AWS creds and never touch a candidate's real index file.
"""
from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO_ROOT / "data" / "sample"
CORPUS_DIR = SAMPLE_DIR / "corpus"
QA_PATH = SAMPLE_DIR / "qa_set.jsonl"


@pytest.fixture(autouse=True)
def offline_env(monkeypatch, tmp_path):
    """Run every test offline, deterministic, and against a throwaway store file."""
    monkeypatch.setenv("BEDROCK_OFFLINE", "1")
    monkeypatch.setenv("BEDROCK_EMBED_DIMS", "256")
    monkeypatch.setenv("STORE_PATH", str(tmp_path / "test_index.db"))
    monkeypatch.setenv("DEFAULT_TENANT", "test-tenant")
    # Ensure no stray real creds change behavior.
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    yield


@pytest.fixture
def corpus_dir() -> Path:
    return CORPUS_DIR


@pytest.fixture
def qa_path() -> Path:
    return QA_PATH


@pytest.fixture
def qa_set():
    """The labeled QA set, loaded via the given loader."""
    from app.store import load_qa_set

    return load_qa_set(QA_PATH)
