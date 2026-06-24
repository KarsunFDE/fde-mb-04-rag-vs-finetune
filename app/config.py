"""GIVEN — environment / settings loader. Working code; do not modify for the crux.

Loads Bedrock + store + cost-model config from the environment (and an optional .env file
if python-dotenv is installed). Centralizes every tunable — including the token prices and
update-frequency knobs the cost model reads — so the crux code reads settings from one place
instead of calling os.getenv() ad hoc.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Best-effort .env load. The starter does not require python-dotenv; if it is not
# installed we silently fall back to the real process environment.
try:  # pragma: no cover - trivial import guard
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    if _ENV_PATH.exists():
        load_dotenv(_ENV_PATH)
except Exception:  # pragma: no cover
    pass


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


# Titan Text Embeddings V2 supports 256 | 512 | 1024 output dimensions.
VALID_EMBED_DIMS = (256, 512, 1024)


@dataclass(frozen=True)
class Settings:
    # --- Bedrock ---
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    embed_model: str = os.getenv("BEDROCK_EMBED_TEXT_MODEL", "amazon.titan-embed-text-v2:0")
    llm_model: str = os.getenv(
        "BEDROCK_LLM_MODEL", "anthropic.claude-3-5-sonnet-20240620-v1:0"
    )
    embed_dims: int = _get_int("BEDROCK_EMBED_DIMS", 1024)
    bedrock_offline: bool = _get_bool("BEDROCK_OFFLINE", False)

    # --- Store ---
    # Default to an on-disk SQLite file next to the repo; tests override to a temp path.
    store_path: str = os.getenv(
        "STORE_PATH",
        str(Path(__file__).resolve().parent.parent / "data" / "index.db"),
    )

    # --- Tenancy (multi-tenant product; pool pattern in the starter store) ---
    default_tenant: str = os.getenv("DEFAULT_TENANT", "karsun-demo")

    # --- Cost-model inputs (read by the candidate's cost model; see COST_MODEL.md) ---
    # Bedrock token prices are per-1,000-tokens. Defaults are illustrative order-of-magnitude
    # figures for Claude 3.5 Sonnet on Bedrock (verify current $ before quoting in a real
    # recommendation). The candidate plugs real volume into these.
    llm_input_price_per_1k: float = _get_float("LLM_INPUT_PRICE_PER_1K", 0.003)
    llm_output_price_per_1k: float = _get_float("LLM_OUTPUT_PRICE_PER_1K", 0.015)
    embed_price_per_1k: float = _get_float("EMBED_PRICE_PER_1K", 0.00002)
    # The feasibility wall for a fine-tuned model on Bedrock: a custom model is ONLY
    # servable via Provisioned Throughput, billed per hour whether or not it gets traffic.
    finetune_train_price_per_1k: float = _get_float("FINETUNE_TRAIN_PRICE_PER_1K", 0.008)
    provisioned_throughput_usd_per_hour: float = _get_float(
        "PROVISIONED_THROUGHPUT_USD_PER_HOUR", 20.50
    )
    # Update-frequency knob: how often the knowledge base changes. Drives "how often must a
    # fine-tuned model be re-trained?" — the axis that favors RAG. One of:
    #   "hourly" | "daily" | "weekly" | "monthly" | "quarterly" | "static"
    kb_update_frequency: str = os.getenv("KB_UPDATE_FREQUENCY", "weekly")
    # Expected sustained query volume (queries/day) — drives the RAG-vs-fine-tune cost
    # crossover (fine-tune's fixed serving bill only amortizes at high volume).
    queries_per_day: int = _get_int("QUERIES_PER_DAY", 500)

    def __post_init__(self) -> None:
        if self.embed_dims not in VALID_EMBED_DIMS:
            raise ValueError(
                f"BEDROCK_EMBED_DIMS={self.embed_dims} invalid; "
                f"Titan v2 supports {VALID_EMBED_DIMS}."
            )


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from the current environment.

    Not cached on purpose: tests mutate env (monkeypatch) between cases.
    """
    return Settings()
