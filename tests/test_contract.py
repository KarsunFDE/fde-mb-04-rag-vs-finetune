"""Contract tests — these DEFINE done for the crux.

They FAIL against the empty starter (every crux function raises NotImplementedError) and
turn GREEN only when the candidate implements rag_answer / specialized_answer / evaluate /
recommend to spec. All run offline (BEDROCK_OFFLINE=1, set in conftest) — no AWS creds.

The given code (config / bedrock / store / evalkit / costs) is exercised here too, so a
candidate can trust the scaffolding while they build the crux.

NOTE on offline mode: embeddings are deterministic but NOT semantic, and `complete` is a
templated stub. So these tests assert the PLUMBING — both paths return well-formed Answers,
evaluate computes scores over the QA set, recommend emits a cost-cited Decision. They do NOT
assert semantic answer quality; that requires real Bedrock and is checked in the submission
quality pass.
"""
from __future__ import annotations

import pytest

from app import compare as crux
from app.bedrock import BedrockClient
from app.config import get_settings
from app.store import VectorStore, iter_corpus


# --- helpers ----------------------------------------------------------------------


def _populate_store(corpus_dir) -> VectorStore:
    """Build + fill a store from the sample corpus using ONLY given code.

    This is what a candidate's RAG path retrieves from. We index whole docs as single chunks
    (chunking is mb-01's crux, not this build's) so rag_answer has something to retrieve.
    """
    settings = get_settings()
    client = BedrockClient(settings)
    store = VectorStore(settings.store_path)
    tenant = settings.default_tenant
    for doc in iter_corpus(corpus_dir):
        [vec] = client.embed_text([doc.text])
        store.upsert(
            id=doc.doc_id,
            tenant_id=tenant,
            doc_id=doc.doc_id,
            chunk_index=0,
            text=doc.text,
            metadata={"source": doc.source, "doc_id": doc.doc_id},
            embedding=vec,
        )
    return store


# --- given-code smoke checks (these pass on the empty starter) ----------------------


def test_given_code_offline_embeddings_normalized():
    client = BedrockClient()
    dims = get_settings().embed_dims
    [vec] = client.embed_text(["hello world"])
    assert len(vec) == dims
    norm = sum(v * v for v in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-5


def test_given_loaders_read_corpus_and_qa(corpus_dir, qa_set):
    docs = list(iter_corpus(corpus_dir))
    assert len(docs) >= 3
    assert any(d.doc_id == "pricing" for d in docs)
    # QA set has a mix of volatile and stable items (the knowledge-update axis)
    assert len(qa_set) >= 8
    assert any(i.volatile for i in qa_set)
    assert any(not i.volatile for i in qa_set)
    # every QA item points at a real corpus doc
    doc_ids = {d.doc_id for d in docs}
    assert all(i.supporting_doc in doc_ids for i in qa_set)


def test_given_costmodel_finetune_serving_floor_dominates():
    """The cost template encodes the feasibility wall: provisioned-throughput serving floor."""
    from app.costs import finetune_monthly_cost, rag_monthly_cost, QueryCost

    pq = QueryCost(llm_input_usd=0.001, llm_output_usd=0.002)
    ft = finetune_monthly_cost(pq, train_tokens=200_000)
    rag = rag_monthly_cost(pq)
    # at default low volume, fine-tune's fixed serving floor dwarfs RAG's all-variable cost
    assert ft.fixed_usd > 0
    assert ft.total_usd > rag.total_usd


# --- CRUX contract: these FAIL until the candidate implements compare.py ------------


def test_rag_answer_returns_grounded_answer_with_citations(corpus_dir):
    store = _populate_store(corpus_dir)
    ans = crux.rag_answer("What is the current Growth plan price?", store=store)
    assert isinstance(ans, crux.Answer)
    assert ans.approach == "rag"
    assert ans.text.strip()
    # RAG retrieved, so it MUST be able to cite — empty sources is a fail for this path
    assert isinstance(ans.sources, list) and len(ans.sources) >= 1
    assert ans.latency_ms >= 0.0


def test_specialized_answer_returns_uncited_answer():
    ans = crux.specialized_answer("What is the current Growth plan price?")
    assert isinstance(ans, crux.Answer)
    assert ans.approach == "specialized"
    assert ans.text.strip()
    # the fine-tune-style path has no retrieved sources to cite
    assert ans.sources == []
    assert ans.latency_ms >= 0.0


def test_evaluate_scores_the_qa_set(qa_set):
    report = crux.evaluate("rag", qa_set)
    assert isinstance(report, crux.EvalReport)
    assert report.approach == "rag"
    assert report.n == len(qa_set)
    # candidate chose at least one accuracy/quality metric
    assert isinstance(report.metrics, dict) and len(report.metrics) >= 1
    for v in report.metrics.values():
        assert 0.0 <= float(v) <= 1.0
    assert report.avg_latency_ms >= 0.0
    assert report.cost_per_query_usd >= 0.0
    # per-item audit trail: one scored answer per QA item
    assert len(report.per_item) == len(qa_set)
    assert all(isinstance(si, crux.ScoredAnswer) for si in report.per_item)


def test_evaluate_runs_for_both_approaches(qa_set):
    rag = crux.evaluate("rag", qa_set)
    spec = crux.evaluate("specialized", qa_set)
    assert rag.approach == "rag"
    assert spec.approach == "specialized"
    assert rag.n == spec.n == len(qa_set)


def test_recommend_emits_cost_cited_decision(qa_set):
    reports = {
        "rag": crux.evaluate("rag", qa_set),
        "specialized": crux.evaluate("specialized", qa_set),
    }
    decision = crux.recommend(reports)
    assert isinstance(decision, crux.Decision)
    assert decision.recommended in {"rag", "specialized", "hybrid"}
    # a recommendation with no reasoning is a FAIL
    assert isinstance(decision.rationale, str) and decision.rationale.strip()
    # ...and a recommendation with no cost basis is a FAIL — the cost model must be cited
    assert isinstance(decision.cost_model, dict) and len(decision.cost_model) >= 1
    # the evidence the call was based on rides along
    assert set(decision.per_approach.keys()) >= {"rag", "specialized"}
