# Architecture — mb-04 RAG vs Fine-Tune

Two views: the local compare flow as built (Phase 1), and the as-if-production AWS
deployment for the recommended approach (RAG).

---

## View 1 — Local / logical component flow (Phase 1)

Both paths share the same labeled QA set and feed into a single `evaluate` step and a single
`recommend` call. The key structural difference is retrieval: the RAG path retrieves and
cites; the specialized path does not.

```mermaid
flowchart TD
  QA["labeled QA set<br/>(12 items: 7 volatile + 5 stable)"]

  subgraph RAG_PATH ["RAG path — app/compare.py:rag_answer"]
    R1["embed question<br/>Bedrock Titan v2"] --> R2["VectorStore.search<br/>top-k=3 chunks"]
    R2 --> R3["stuff CONTEXT block<br/>~1 200 input tokens"]
    R3 --> R4["Bedrock Claude 3.5 Sonnet<br/>grounded prompt"]
    R4 --> R5["Answer<br/>approach=rag<br/>sources=[doc_ids]"]
  end

  subgraph SPEC_PATH ["Specialized path — app/compare.py:specialized_answer"]
    S1["few-shot exemplars<br/>baked into prompt<br/>(~400 tokens)"] --> S2["Bedrock Claude 3.5 Sonnet<br/>no retrieval"]
    S2 --> S3["Answer<br/>approach=specialized<br/>sources=[]"]
  end

  QA --> RAG_PATH
  QA --> SPEC_PATH

  subgraph EVAL ["evaluate() — app/compare.py"]
    E1["token_f1<br/>deterministic, offline"] 
    E2["judge_score<br/>LLM-as-judge<br/>(faithfulness + correctness)"]
    E3["cost_per_query_usd<br/>app/costs.py"]
    E1 & E2 & E3 --> E4["EvalReport<br/>metrics + per_item audit trail"]
  end

  R5 --> EVAL
  S3 --> EVAL

  COST["cost model<br/>app/costs.py<br/>rag_monthly_cost vs<br/>finetune_monthly_cost<br/>crossover: ~197k qpd"]

  EVAL --> REC["recommend()<br/>Decision<br/>recommended=rag"]
  COST --> REC
```

**Notes:**
- **Metrics:** Two-tier (EXAMPLE ADR). `token_f1` runs offline on deterministic fake
  embeddings + templated `complete` — it's the CI regression gate. `judge_score` runs the
  LLM as a strict grader on correctness and faithfulness; offline numbers are plumbing-only
  (real Bedrock needed for meaningful quality signal). Both are reported in `EvalReport.metrics`.
- **Knowledge-update-frequency axis:** The 7 volatile QA items (pricing, SLA, product
  version, SOC 2 status) are where the two paths diverge. RAG re-reads the live document and
  stays current; the specialized path's few-shot exemplars are frozen at write-time and go
  stale when a fact changes. Evaluating the volatile subset separately quantifies this gap.
- **Why RAG can cite and specialized cannot:** RAG retrieved specific document chunks and
  stores their `doc_id` in `Answer.sources` — the audit trail is a natural by-product of
  retrieval. The specialized path carries knowledge in the prompt/exemplars (simulating
  fine-tuned weights); there is no document lookup and therefore no source to cite.
  `Answer.sources == []` by design and contract.

---

## View 2 — As-if-production on AWS (RAG recommended)

This is a paper exercise — it is NOT provisioned. It shows what the Phase-1 RAG implementation
becomes on AWS, why each component is chosen, and where the cost levers live.

```mermaid
flowchart LR
  subgraph INGEST ["Ingestion pipeline (run on KB change)"]
    S3["S3\nKnowledge Base\n.md / .txt docs"] --> LAMBDA_ING["Lambda\ningestion job"]
    LAMBDA_ING --> TITAN["Bedrock\nTitan Text\nEmbeddings v2\n$0.00002/1k tokens"]
    TITAN --> OSS["OpenSearch Serverless\nvector collection\n~$100-300/mo at this scale"]
  end

  subgraph QUERY ["Query path (per request)"]
    API["API Gateway\n+ Lambda\nquery handler"] --> EMBED2["Bedrock\nTitan embed\nquery (~30 tokens)"]
    EMBED2 --> RETRIEVE["OpenSearch Serverless\ntop-k=3 retrieval\ntenant-filtered"]
    RETRIEVE --> STUFF["context assembly\n~1 200 input tokens\n← cost lever: k × chunk_size"]
    STUFF --> GEN["Bedrock\nClaude 3.5 Sonnet\ngrounded generation\n$0.003/1k in, $0.015/1k out"]
    GEN --> ANSWER["Answer\n+ sources cited"]
  end

  subgraph AUDIT ["Audit trail"]
    ANSWER --> DDB["DynamoDB\naudit log\nquery_id · tenant · question\n· sources_cited · timestamp"]
  end

  OSS --> RETRIEVE
```

**Defend the approach for THIS client:**
- **Deciding axis:** Knowledge-update frequency. The KB updates weekly (or ad-hoc for
  emergency pricing changes). A fine-tuned snapshot would be stale within its re-train
  window; RAG reflects the current document on the next query after ingestion completes.
  The ingestion Lambda can be triggered by an S3 `ObjectCreated` event — KB is always current
  within minutes of a file update, with no re-training required.
- **Biggest cost lever:** The stuffed context tokens re-paid on every query (k × chunk_size
  × $0.003/1k). At k=3 and ~400 tokens/chunk, that's ~1 200 input tokens per query. To
  reduce this: (a) decrease k (fewer chunks, less context, lower recall — tradeoff),
  (b) use smaller chunks (requires a chunking strategy, risk of losing answer context),
  (c) switch to a cheaper generation model for low-sensitivity questions (e.g. Haiku at
  ~10× cheaper input). The OpenSearch Serverless cost (~$100–$300/mo) is secondary.
- **What would flip the recommendation:** If the KB becomes fully static AND citation
  requirements are waived AND sustained query volume exceeds ~197 000 queries/day, then
  fine-tune's lower per-query variable cost could justify the $14,965/mo Provisioned
  Throughput floor. Under the Phase-2 mutation (hourly updates + hard citations), RAG
  is even more strongly favored — hourly re-trains would cost an additional ~$1,152/mo on
  top of the PT floor, and the citation requirement is a hard blocker the fine-tune path
  cannot meet by design.
