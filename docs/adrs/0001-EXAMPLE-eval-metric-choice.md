# ADR-0001 (EXAMPLE): Evaluation metric for scoring answers in the comparison

> **THIS IS A WORKED EXAMPLE — READ IT, DON'T COPY IT.** It models the bar your own ADRs
> must clear (real alternatives, real costs), on a decision **adjacent to** the crux. It
> decides the *eval metric* used inside `evaluate()` — NOT the RAG-vs-fine-tune
> recommendation, which is yours to defend in a new ADR (`0003-rag-vs-finetune-decision.md`).
> Notice the shape: a specific decision, genuinely-considered alternatives each with a
> concrete rejection reason, and an honest "what we gave up."

- **Status:** Accepted
- **Date:** 2026-06-24
- **Deciders:** starter author (example)

## Context

`evaluate(approach, qa_set)` must score each generated answer against a gold answer so the
two approaches can be compared on accuracy/faithfulness. The choice of metric directly shapes
the recommendation, so it must be defensible. Constraints (SPEC §2): the harness has to run
**offline** in CI (deterministic fake embeddings + a templated `complete`), candidates iterate
without burning Bedrock tokens, and only the final quality pass uses real Bedrock. The QA set
is small (~12 items) and mixes short factual answers with one-sentence explanations. We need a
metric that (a) gives useful signal offline for plumbing, and (b) escalates to a trustworthy
quality signal with real Bedrock — including **faithfulness**, the metric that catches
hallucination.

## Decision

Use a **two-tier metric**: `token_f1` (bag-of-words F1 vs gold) as the always-on, offline,
deterministic accuracy gate, **plus** an **LLM-as-judge** faithfulness+correctness score
(`judge_prompt` → `BedrockClient.complete` → `parse_judge_score`) as the primary quality
metric when real Bedrock creds are present. Report both in `EvalReport.metrics`; weight the
judge score for the recommendation, fall back to `token_f1` offline.

## Alternatives considered

- **Exact-match only** — normalized string equality vs gold.
  - Pros: trivially deterministic, zero extra model spend, perfect for a regression gate.
  - Cons / why rejected as the *primary* metric: brutally brittle. "$89 per seat per month"
    vs "the Growth plan costs $89/seat/mo" scores 0.0 despite being correct. Punishes every
    correct paraphrase; useless for the one-sentence-explanation items.
- **Embedding similarity only** — cosine of the answer vs gold embeddings.
  - Pros: paraphrase-tolerant, cheap, offline-able with the given fake embeddings.
  - Cons / why rejected as primary: a fluent-but-WRONG answer can score high (semantically
    near the gold yet factually off), and it can't see whether the answer is *grounded in the
    retrieved sources* — so it cannot measure faithfulness, the metric that actually
    distinguishes RAG quality. Offline the fake embeddings aren't even semantic, so it's
    plumbing-only there anyway.
- **LLM-as-judge only** — a model scores correctness + faithfulness per item.
  - Pros: closest to human judgment (RAGAS reports ~0.95 agreement on faithfulness); the only
    option that catches hallucination and checks grounding against sources.
  - Cons / why not *only*: costs an extra LLM call per item ($ + latency), is non-deterministic,
    carries judge bias (verbosity, self-preference, position effects) that must be validated,
    and **can't run for real in offline CI** (the stub `complete` makes it plumbing-only). A
    metric that doesn't run in CI can't be the regression gate.

## Consequences / costs

- **Gained:** a fast deterministic gate that runs everywhere (`token_f1`) AND a
  human-aligned quality + faithfulness signal where it matters (judge, real Bedrock). The
  recommendation rests on faithfulness, not just lexical overlap — which is exactly the axis
  that separates the two approaches (only RAG has sources to be faithful to).
- **Accepted cost:** two metrics to maintain and reconcile; the judge adds one LLM call per
  QA item (manageable at ~12 items, would need sampling at scale) and must be bias-checked
  before its numbers are trusted; offline judge numbers are plumbing-only.
- **Revisit trigger:** if the QA set grows past a few hundred items, swap per-item judging for
  a sampled subset, or adopt a maintained framework (RAGAS) rather than the hand-rolled judge.

## Status notes

This decides *how we measure*, deliberately leaving *what we recommend* open. Your
`0003-rag-vs-finetune-decision.md` consumes these scores; don't let the metric choice
pre-decide the recommendation.
