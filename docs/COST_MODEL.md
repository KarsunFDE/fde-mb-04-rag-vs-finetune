# Cost model — how to use `app/costs.py`

The cost model is the analytical heart of mb-04. `recommend()` must cite it, and your
decision ADR must show the RAG-vs-fine-tune monthly comparison + the crossover. `app/costs.py`
gives you the helpers; you supply the volume and token counts.

## The two cost shapes

**RAG — all variable, no floor.** Per query you pay: one query-embedding + LLM input tokens
(system + **stuffed retrieved context** + question) + LLM output tokens. The stuffed context
is the cost driver — re-paid on *every* query. No training cost. No serving commitment. Cost
scales smoothly with traffic and the KB updates instantly.

**Fine-tune — small per-query, big fixed floor.** Per query you pay a *smaller* prompt (no
retrieved context — knowledge is in the weights). But two fixed lines dominate:
1. **Training**, charged per 1,000 tokens, paid *again every re-train* — and you must re-train
   every time a fact changes (the `kb_update_frequency` knob multiplies this).
2. **Provisioned Throughput** — a custom model on Bedrock can ONLY be served this way, billed
   **per hour per model unit whether or not it gets traffic** (~$20/hr no-commit ≈ **$15k/month
   floor**). This is the feasibility wall, not the per-token price.

## The crossover

Fine-tune only wins on cost when sustained volume is high enough that its cheaper per-query
prompt offsets the fixed serving floor. At low / spiky volume (a typical internal KB
assistant), RAG is dramatically cheaper. Your job: compute both monthly totals at the client's
expected `queries_per_day`, find the QPS at which they cross, and state which side of the
crossover the client is on.

## Worked sketch

```python
from app.config import get_settings
from app.costs import (rag_query_cost, specialized_query_cost,
                       rag_monthly_cost, finetune_monthly_cost)

s = get_settings()  # reads token prices + queries_per_day + kb_update_frequency from .env
rag_pq  = rag_query_cost(context_tokens=1200, question_tokens=30, output_tokens=120)
spec_pq = specialized_query_cost(prompt_tokens=400, output_tokens=120)

rag_m  = rag_monthly_cost(rag_pq)
ft_m   = finetune_monthly_cost(spec_pq, train_tokens=200_000)

print(rag_m.total_usd, ft_m.total_usd)   # cite these in recommend().cost_model + your ADR
```

The default knobs in `.env.example` (`KB_UPDATE_FREQUENCY`, `QUERIES_PER_DAY`,
`PROVISIONED_THROUGHPUT_USD_PER_HOUR`, the price-per-1k lines) are illustrative. Verify
current Bedrock pricing before quoting numbers in a real recommendation.
