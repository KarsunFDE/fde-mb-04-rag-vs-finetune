"""THE CRUX — YOU implement this. Everything else in app/ is given and working.

Real-world framing: a client wants an LLM that answers questions from THEIR knowledge base.
You must implement BOTH a RAG approach and a "fine-tune-style" specialized approach on the
SAME task, EVALUATE both on a labeled Q&A set, and deliver a DEFENSIBLE recommendation that
weighs use case, knowledge-update frequency, implementation complexity, accuracy, and
operational/API cost.

This is the most ANALYSIS-heavy of the four builds. The grade is on your REASONING and your
COST MODEL — not on training a model on a GPU. You will be asked, out loud, in an interview:
*"RAG or fine-tune for this client, and why — defend it against the alternative, with costs."*
A working pipeline you cannot defend is a FAIL (SPEC §0).

You own the single hardest 20%: the comparison itself + the recommendation. The data types
below are FIXED (the contract tests construct/inspect them). The four functions raise
NotImplementedError — replace each body with your implementation.

Read REQUIREMENTS.md (Phase 1 acceptance bar) and fill SCOPING.md BEFORE you write code.

Given building blocks you should use (do not reinvent):
    from app.config   import get_settings, Settings
    from app.bedrock  import BedrockClient        # .embed_text(...), .complete(prompt, system)
    from app.store    import VectorStore, StoredHit, iter_corpus, load_qa_set, QAItem, CorpusDoc
    from app.evalkit  import exact_match, token_f1, embedding_similarity, judge_prompt, parse_judge_score
    from app.costs    import (rag_query_cost, specialized_query_cost,
                              rag_monthly_cost, finetune_monthly_cost, QueryCost, MonthlyCost)

The "fine-tune without a GPU" contract (READ THIS):
    Real fine-tuning is heavy and costly, so `specialized_answer` implements a SPECIALIZED
    path — few-shot exemplars, prompt-specialization, or a documented small-adapter MOCK —
    that STANDS IN for the fine-tuned behavior. You do NOT train on a GPU. In parallel you
    must build the COST / FEASIBILITY MODEL for what a *real* fine-tune would take (use
    app/costs.py: training $/1k tokens × re-train frequency + the Provisioned-Throughput
    serving floor). The reasoning + the cost model are the deliverable, not GPU hours.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# ----------------------------------------------------------------------------------
# FIXED DATA TYPES — do not rename fields; the contract tests construct/inspect these.
# ----------------------------------------------------------------------------------

Approach = Literal["rag", "specialized"]


@dataclass
class Answer:
    """One generated answer from either approach.

    REQUIRED fields the contract test inspects:
        - text     : the generated answer string (non-empty)
        - approach : "rag" | "specialized" — which path produced it
        - sources  : list of doc_ids cited as evidence. RAG MUST populate this (it's the
                     audit-trail / faithfulness handle and a key axis in the recommendation).
                     The specialized path will typically return [] — and your recommendation
                     should reckon with *why* it can't cite. Do not fake citations.
        - latency_ms : wall-clock generation latency in milliseconds (>= 0.0). Feeds the
                       latency axis of the eval.
    `usage` is free-form (e.g. token counts) you can thread into the cost model.
    """

    text: str
    approach: Approach
    sources: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredAnswer:
    """An Answer plus its per-item scores. `scores` maps metric-name -> [0,1] float."""

    item_id: str
    answer: Answer
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class EvalReport:
    """Aggregate evaluation of ONE approach over the QA set.

    The contract test checks: `approach` is set, `n` == number of QA items scored,
    `metrics` is non-empty (your chosen aggregate metric(s), each a [0,1] float),
    `avg_latency_ms` >= 0, and `cost_per_query_usd` >= 0 (from your cost model).
    `per_item` carries the ScoredAnswers so a result is explainable after the fact.
    """

    approach: Approach
    n: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    avg_latency_ms: float = 0.0
    cost_per_query_usd: float = 0.0
    per_item: list[ScoredAnswer] = field(default_factory=list)


@dataclass
class Decision:
    """The defensible recommendation. This is the whole point of the build.

    The contract test checks:
        - `recommended` is "rag" | "specialized" (or "hybrid" if you justify it)
        - `rationale` is a non-empty string that names the deciding axes
        - `cost_model` is a non-empty dict citing the cost comparison (e.g. monthly $ per
          approach, the crossover volume) — a recommendation with no cost basis is a FAIL
        - `per_approach` maps each approach -> its EvalReport (the evidence)
    Your written, defended version lives in docs/adrs/0003-rag-vs-finetune-decision.md.
    """

    recommended: str
    rationale: str
    cost_model: dict[str, Any] = field(default_factory=dict)
    per_approach: dict[str, EvalReport] = field(default_factory=dict)


# ----------------------------------------------------------------------------------
# CRUX FUNCTIONS — implement all four. Leave the types above untouched.
# ----------------------------------------------------------------------------------


def rag_answer(question: str, *, store: "VectorStore") -> Answer:
    """RAG path: retrieve from `store`, stuff context into a prompt, generate via Bedrock.

    YOU own retrieval + the prompt. Decide and be able to DEFEND:
      1. RETRIEVAL — embed the question (same way the corpus was embedded), search the store
         for top-k chunks within the tenant (get_settings().default_tenant). What k? Why?
      2. CONTEXT ASSEMBLY — how you stuff retrieved chunks into the prompt (order, dedupe,
         token budget). This is the RAG cost driver — every query re-pays for this context.
      3. GENERATION — call BedrockClient.complete(prompt, system=...). Instruct the model to
         answer ONLY from the provided sources (grounding → faithfulness).
      4. CITATIONS — populate Answer.sources with the doc_ids you retrieved. This is the
         audit trail and the faithfulness handle — and a decisive axis in your recommendation.

    Contract:
      - returns an Answer with approach == "rag", non-empty `text`
      - `sources` is non-empty for a corpus that has any relevant chunk (you retrieved, so
        you can cite) — do NOT return [] for RAG
      - `latency_ms` >= 0.0 (measure it; it feeds the eval)
    Works offline (BEDROCK_OFFLINE=1): fake embeddings + the templated `complete` stub let
    you wire + run this without creds. Real answer quality needs real Bedrock.

    Tip: the offline `complete` stub echoes the context line most overlapping the question
    when you pass a "CONTEXT:" / "SOURCES:" block and a "QUESTION:" line — structure your
    prompt that way and offline plumbing will surface a plausible answer.
    """
    raise NotImplementedError(
        "Implement rag_answer(): retrieve top-k from the store, stuff context into a grounded "
        "prompt, generate via BedrockClient.complete, and CITE the retrieved doc_ids in "
        "Answer.sources. See the docstring contract and REQUIREMENTS.md Phase 1."
    )


def specialized_answer(question: str) -> Answer:
    """"Fine-tune-style" path: answer WITHOUT retrieval, via a specialized prompt.

    Because real fine-tuning is heavy/costly, you implement a SPECIALIZED stand-in — pick ONE
    and DEFEND it:
      - FEW-SHOT: a curated set of (question, ideal-answer) exemplars baked into the prompt
        so the model mimics the target behavior/format.
      - PROMPT-SPECIALIZATION: a strong domain system prompt that encodes the behavior/voice
        a fine-tune would otherwise bake into weights.
      - SMALL-ADAPTER MOCK: a documented lookup/stub that simulates a fine-tuned model's
        baked-in answers (clearly labelled as a mock of the trained behavior).
    No GPU. No retrieval store. The KNOWLEDGE comes from the prompt/exemplars, the way a
    fine-tuned model carries it in its weights — which is exactly why this path:
      - has NO sources to cite (leave Answer.sources == []), and
      - goes STALE when a fact changes (it cannot re-read an updated doc). Your eval on the
        `volatile` QA items should expose this, and your recommendation must reckon with it.

    Contract:
      - returns an Answer with approach == "specialized", non-empty `text`
      - `sources` == [] (this path cannot cite — do not fabricate citations)
      - `latency_ms` >= 0.0
    Pair this with the cost/feasibility model in app/costs.py for what a REAL fine-tune would
    take (training $/1k tokens × re-train frequency + the Provisioned-Throughput serving
    floor). The model + the reasoning are the deliverable.
    """
    raise NotImplementedError(
        "Implement specialized_answer(): a few-shot / prompt-specialization / documented "
        "small-adapter MOCK that answers WITHOUT retrieval and WITHOUT citations, plus the "
        "real-fine-tune cost model in app/costs.py. See REQUIREMENTS.md Phase 1."
    )


def evaluate(approach: Approach, qa_set: list["QAItem"]) -> EvalReport:
    """Score one approach over the labeled QA set: accuracy/faithfulness + latency + $/query.

    For each QAItem: generate an Answer with the chosen approach (rag_answer needs a store you
    build + populate from data/sample/corpus; specialized_answer doesn't), then SCORE it.

    YOU own the metric choice + wiring (this is the EXAMPLE-ADR decision — see
    docs/adrs/0001-EXAMPLE-eval-metric-choice.md). Use app/evalkit.py building blocks:
    exact_match / token_f1 / embedding_similarity, and/or LLM-as-judge via judge_prompt +
    parse_judge_score for correctness AND faithfulness. Justify which metric(s) and why.

    You must surface, at minimum:
      - an accuracy/quality aggregate in `metrics` (e.g. mean token_f1 or judge score)
      - `avg_latency_ms` across items
      - `cost_per_query_usd` from app/costs.py (estimate the token counts for this approach)
      - `per_item` ScoredAnswers (the audit trail — a result must be explainable)
    Bonus axis that decides the build: report quality on the `volatile` subset separately if
    you can — that's where the knowledge-update-frequency story lives.

    Contract:
      - returns an EvalReport with `approach` set, `n == len(qa_set)`, non-empty `metrics`,
        `avg_latency_ms >= 0`, `cost_per_query_usd >= 0`, and one `per_item` per QA item
    Runs offline (deterministic stubs) for plumbing; real metric quality needs real Bedrock.
    """
    raise NotImplementedError(
        "Implement evaluate(): generate + score each QA item for `approach`, choose & defend "
        "your metric(s), and fill EvalReport (metrics, avg_latency_ms, cost_per_query_usd, "
        "per_item). See the docstring contract and REQUIREMENTS.md Phase 1."
    )


def recommend(reports: dict[str, "EvalReport"]) -> Decision:
    """Produce the DEFENSIBLE recommendation from the two EvalReports.

    `reports` maps approach -> EvalReport (expects keys "rag" and "specialized"). Weigh the
    axes from your research + SCOPING: use case, KNOWLEDGE-UPDATE FREQUENCY (the dominant axis
    for this client), citations/verifiability, accuracy/faithfulness, latency, implementation
    complexity, and operational/API COST. Build a cost comparison with app/costs.py
    (rag_monthly_cost vs finetune_monthly_cost) and find the crossover.

    Contract:
      - returns a Decision whose `recommended` is "rag" | "specialized" | "hybrid"
      - `rationale` is non-empty and NAMES the deciding axes (not "it's better")
      - `cost_model` is a NON-EMPTY dict citing the cost comparison (e.g. {"rag_monthly_usd":
        ..., "finetune_monthly_usd": ..., "crossover_qps": ...}). A recommendation with no
        cost basis is a FAIL — the contract test asserts cost_model is non-empty.
      - `per_approach` carries the EvalReports you based the call on (the evidence)
    The full written defense lives in docs/adrs/0003-rag-vs-finetune-decision.md (you author
    it — the starter does NOT make the call for you).
    """
    raise NotImplementedError(
        "Implement recommend(): weigh the axes (esp. knowledge-update frequency + citations + "
        "cost), build the cost comparison via app/costs.py, and emit a Decision with a "
        "non-empty cost_model and an axis-naming rationale. See REQUIREMENTS.md Phase 1."
    )
