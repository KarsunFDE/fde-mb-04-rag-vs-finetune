# mb-04 — RAG vs Fine-Tune (comparative analysis)

**A client wants an LLM that answers from THEIR knowledge base.** Implement BOTH approaches —
RAG and a "fine-tune-style" specialized path — on the SAME task, evaluate them on a labeled
Q&A set, and deliver a **defensible recommendation** weighing use case, knowledge-update
frequency, implementation complexity, accuracy/faithfulness, and operational/API cost.
**Treat this as production** even though it runs on your laptop. This is the most
**analysis-heavy** of the four builds — the deliverable is your reasoning + cost model.

> ### The FDE bar
> You will be evaluated on whether you (a) **scoped before building** and (b) can **defend
> every decision with alternatives + costs**. A working happy path with no defensible
> recommendation is a **FAIL**. The interview question is: *"RAG or fine-tune for this
> client, and why — defend it against the alternative, with the cost crossover."*

## What's given vs what's yours

| Area | File | Status |
|------|------|--------|
| Env / settings + cost-model knobs | `app/config.py` | **GIVEN** (working) |
| Bedrock wrapper + offline fakes (embeddings + templated `complete`) | `app/bedrock.py` | **GIVEN** (working) |
| Retrieval store + corpus/QA loaders | `app/store.py` | **GIVEN** (working) |
| Eval scoring helpers (exact-match / token-F1 / embedding-sim / judge) | `app/evalkit.py` | **GIVEN** (working) |
| Cost-model template (token prices, update-frequency knobs, serving floor) | `app/costs.py` | **GIVEN** (working) |
| Domain corpus + labeled QA set (with **volatile** items) | `data/sample/` | **GIVEN** |
| Contract tests | `tests/test_contract.py` | **GIVEN** (red until you build) |
| **THE CRUX** — `rag_answer`, `specialized_answer`, `evaluate`, `recommend` | `app/compare.py` | **YOURS** |

Everything except `app/compare.py` is built for you so your effort lands on the single
hardest 20%: **the comparison itself + the defensible recommendation** (and the cost model
behind it).

### The "fine-tune without a GPU" rule
Real fine-tuning is heavy and costly, so `specialized_answer` implements a **specialized
stand-in** — few-shot exemplars, prompt-specialization, or a documented small-adapter mock —
for the fine-tuned behavior. You do **not** train on a GPU. In parallel you build the
**cost/feasibility model** for what a *real* fine-tune would take (training $/1k tokens ×
re-train frequency + the Bedrock Provisioned-Throughput serving floor). The reasoning + the
cost model are the deliverable. See `docs/COST_MODEL.md`.

## Setup

```bash
make setup                 # venv + pinned deps + seed .env from .env.example
source .venv/bin/activate
make test                  # contract tests, offline — red until you implement the crux
```

- **Bedrock:** set AWS creds in `.env` (see `.env.example`) for real answers + real
  accuracy/faithfulness numbers. Region + model ids are pre-seeded.
- **`BEDROCK_OFFLINE=1`:** runs the whole compare + eval pipeline + tests with
  **deterministic fake embeddings** and a **templated `complete`** — no creds, no token
  spend. The crux is fully exercisable offline; only the final quality numbers need real
  Bedrock (offline answers are plumbing, not semantic).
- **Docker is optional.** The starter store is SQLite (no infra). `make infra` only stands up
  Qdrant/MinIO if you want to A/B them for the as-if-prod exercise.

## The day's loop (order is mandatory — scope before code)

1. **Scope** — fill `SCOPING.md` completely. *If you didn't scope, you don't pass.*
2. **Design** — read the EXAMPLE ADR (eval-metric choice), then plan your approaches + cost
   model. Edit both `docs/diagrams/architecture.md` views (compare flow + as-if-prod AWS).
3. **Build the crux** — implement the four functions in `app/compare.py`.
4. **Tests green** — `make test` passes offline; confirm real accuracy/faithfulness + the
   cost comparison with real Bedrock.
5. **Decide** — author `docs/adrs/0003-rag-vs-finetune-decision.md`: the defensible
   recommendation, with alternatives + costs + the crossover.
6. **Teach-back** — write the PR's teach-back + defend-your-design notes.

## Definition of done

See `docs/DELIVERABLES.md`. Mechanically: `make validate-submission` exits 0. Substantively:
you can defend "RAG or fine-tune for this client, why not the other, and where's the cost
crossover" out loud.

## Reference

- `REQUIREMENTS.md` — Phase 1 ask + acceptance bar, Phase 2 follow-ups (mutation + observability).
- `docs/adrs/0001-EXAMPLE-eval-metric-choice.md` — a worked ADR showing the bar (the eval
  metric — adjacent to, not, your RAG-vs-FT call).
- `docs/COST_MODEL.md` — how to use `app/costs.py` + the Provisioned-Throughput feasibility wall.
