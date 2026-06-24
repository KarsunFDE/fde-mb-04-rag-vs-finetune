"""GIVEN — cost-model TEMPLATE. Working helpers; the candidate plugs in real volume + uses
these in `recommend()`. Do not treat the default numbers as gospel — they are illustrative
order-of-magnitude figures (verify current Bedrock $ before quoting in a real recommendation).

The cost model is the analytical heart of this build. It exists to force the candidate to
reason about the RAG-vs-fine-tune **cost crossover** — fine-tuning's fixed serving bill only
amortizes at high, sustained volume — instead of waving hands. `recommend()` MUST cite a
cost model (the contract test checks the Decision references it).

Two facts the cohort routinely gets wrong, encoded here:
  1. RAG's per-query cost is dominated by the STUFFED CONTEXT — every query re-pays for the
     retrieved chunks in LLM input tokens.
  2. A fine-tuned model on Bedrock can ONLY be served via Provisioned Throughput, billed
     PER HOUR whether or not it gets traffic (~$15k/month floor). That fixed cost is the
     feasibility wall, not the per-token training price.

Token prices + volume knobs come from `Settings` (app/config.py / .env).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings, get_settings

# Rough multiplier: how often a fine-tuned model must be RE-TRAINED to stay current, per
# month, as a function of how often the knowledge base changes. The candidate reads this to
# show that high update-frequency multiplies fine-tune cost (and staleness risk) — the axis
# that favors RAG.
RETRAIN_RUNS_PER_MONTH = {
    "hourly": 720,
    "daily": 30,
    "weekly": 4,
    "monthly": 1,
    "quarterly": 0.33,
    "static": 0.0,
}

HOURS_PER_MONTH = 730  # ~24 * 30.4


@dataclass
class QueryCost:
    """Per-query cost breakdown for one approach (all figures in USD)."""

    embed_usd: float = 0.0       # retrieval embedding call (RAG only)
    llm_input_usd: float = 0.0   # prompt input tokens (context + question)
    llm_output_usd: float = 0.0  # generated answer tokens

    @property
    def total_usd(self) -> float:
        return self.embed_usd + self.llm_input_usd + self.llm_output_usd


def rag_query_cost(
    *,
    context_tokens: int,
    question_tokens: int,
    output_tokens: int,
    settings: Settings | None = None,
) -> QueryCost:
    """Cost of ONE RAG query: 1 query-embedding + LLM over (system+context+question)+output.

    The `context_tokens` term is the RAG cost driver — it's re-paid every single query.
    """
    s = settings or get_settings()
    in_tokens = context_tokens + question_tokens
    return QueryCost(
        embed_usd=(question_tokens / 1000.0) * s.embed_price_per_1k,
        llm_input_usd=(in_tokens / 1000.0) * s.llm_input_price_per_1k,
        llm_output_usd=(output_tokens / 1000.0) * s.llm_output_price_per_1k,
    )


def specialized_query_cost(
    *,
    prompt_tokens: int,
    output_tokens: int,
    settings: Settings | None = None,
) -> QueryCost:
    """Cost of ONE specialized/fine-tuned query: no retrieval, smaller fixed prompt.

    A fine-tuned model needs no stuffed context (knowledge is in the weights / few-shot
    exemplars), so its per-query INPUT is smaller — the per-call saving that, at high
    volume, can offset the fixed serving bill below.
    """
    s = settings or get_settings()
    return QueryCost(
        llm_input_usd=(prompt_tokens / 1000.0) * s.llm_input_price_per_1k,
        llm_output_usd=(output_tokens / 1000.0) * s.llm_output_price_per_1k,
    )


@dataclass
class MonthlyCost:
    """Monthly total for an approach: variable (per-query × volume) + fixed lines."""

    approach: str
    variable_usd: float = 0.0           # per-query cost × queries/month
    fixed_usd: float = 0.0              # serving floor / re-train / infra
    notes: list[str] = field(default_factory=list)

    @property
    def total_usd(self) -> float:
        return self.variable_usd + self.fixed_usd


def rag_monthly_cost(per_query: QueryCost, *, settings: Settings | None = None) -> MonthlyCost:
    """RAG monthly cost: per-query × volume, plus a (modest) vector-DB infra line.

    Candidate may override the infra line; the point is RAG has ~no fixed serving floor and
    ~no training cost — it scales smoothly with traffic.
    """
    s = settings or get_settings()
    qpm = s.queries_per_day * 30.4
    return MonthlyCost(
        approach="rag",
        variable_usd=per_query.total_usd * qpm,
        fixed_usd=0.0,  # candidate: add a vector-DB infra estimate if you stand one up
        notes=[
            f"{int(qpm)} queries/month at ${per_query.total_usd:.5f}/query",
            "no training cost; no provisioned-throughput floor; reflects KB changes instantly",
        ],
    )


def finetune_monthly_cost(
    per_query: QueryCost,
    *,
    train_tokens: int,
    settings: Settings | None = None,
) -> MonthlyCost:
    """Fine-tune monthly cost: per-query × volume + RE-TRAIN runs + the Provisioned-Throughput floor.

    The fixed line is dominated by Provisioned Throughput — a custom model on Bedrock is
    billed PER HOUR to keep it servable, traffic or not. That floor (~$15k/month) is the
    feasibility wall the candidate must weigh against expected volume.
    """
    s = settings or get_settings()
    qpm = s.queries_per_day * 30.4
    retrains = RETRAIN_RUNS_PER_MONTH.get(s.kb_update_frequency, 4)
    train_cost = (train_tokens / 1000.0) * s.finetune_train_price_per_1k * retrains
    serving_floor = s.provisioned_throughput_usd_per_hour * HOURS_PER_MONTH
    return MonthlyCost(
        approach="finetune",
        variable_usd=per_query.total_usd * qpm,
        fixed_usd=train_cost + serving_floor,
        notes=[
            f"{int(qpm)} queries/month at ${per_query.total_usd:.5f}/query",
            f"re-train x{retrains}/mo (kb_update_frequency={s.kb_update_frequency}) "
            f"= ${train_cost:,.2f}/mo",
            f"provisioned-throughput serving floor "
            f"= ${serving_floor:,.2f}/mo (billed whether or not it gets traffic)",
        ],
    )
