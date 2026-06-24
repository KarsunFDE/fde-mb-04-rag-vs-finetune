# Architecture — mb-04 RAG vs Fine-Tune

Two views are required from you. The skeleton below shows the fences and headers only.
Replace the marked blocks with your real design. **Both views must be edited to pass
`validate.sh --submission`.**

<!-- CANDIDATE: replace this skeleton -->

---

## View 1 — Local / logical component flow (Phase 1)

Show BOTH compare paths side by side as you actually built them, feeding one eval + one
recommendation. At minimum: the shared QA set; the RAG path (embed query → retrieve from
store → stuff context → generate → cite sources); the specialized/"fine-tune-style" path
(few-shot/prompt-specialization → generate, NO retrieval, NO citations); the `evaluate`
step scoring both; and `recommend` consuming both reports + the cost model.

```mermaid
flowchart TD
  %% CANDIDATE: replace with your real component flow
  QA[labeled QA set<br/>volatile + stable] --> EVAL
  subgraph RAG path
    Q1[question] --> RET[retrieve top-k<br/>VectorStore] --> CTX[stuff context] --> G1[generate<br/>Bedrock] --> A1[Answer + sources]
  end
  subgraph Specialized path
    Q2[question] --> FS[few-shot / prompt-spec] --> G2[generate<br/>Bedrock] --> A2[Answer, no sources]
  end
  A1 --> EVAL[evaluate<br/>accuracy/faithfulness + latency + $/query]
  A2 --> EVAL
  COST[cost model<br/>app/costs.py] --> REC
  EVAL --> REC[recommend<br/>Decision]
```

Notes (fill in):
- Which metric(s) you scored on and why (see EXAMPLE ADR): ...
- Where the knowledge-update-frequency axis shows up (volatile QA subset): ...
- Why RAG can cite and the specialized path cannot: ...

---

## View 2 — As-if-production on AWS (paper exercise, REQUIRED)

You will NOT provision this — but you must be able to defend it for the approach you
recommend. Show what the recommended approach becomes on AWS, *why*, and the **cost lever**
on each piece. Address at minimum:

- **If you recommend RAG:** raw docs in S3, an ingestion/embedding path (Bedrock Titan), the
  production vector store (e.g. OpenSearch Serverless / Aurora pgvector / Bedrock Knowledge
  Bases), the generation call (Bedrock), and the audit trail of cited sources. Cost lever:
  the stuffed-context tokens re-paid every query.
- **If you recommend fine-tune:** the training data pipeline, the Bedrock custom-model job,
  and — the feasibility wall — **Provisioned Throughput** to serve it (billed per hour
  whether or not it gets traffic, ~$15k/month floor). Cost lever: the serving floor vs QPS.
- **If you recommend hybrid:** show both, and where each contributes (fine-tune for behavior,
  RAG for current facts).

```mermaid
flowchart LR
  %% CANDIDATE: replace with your as-if-prod AWS deployment for the approach you recommend
  S3[(S3<br/>knowledge base)] --> EMB[Bedrock<br/>embeddings]
  EMB --> VDB[(Vector store<br/>OpenSearch / pgvector / KB)]
  API[Query API] --> RET2[retrieve] --> VDB
  RET2 --> GEN[Bedrock<br/>generate + cite]
  GEN --> AUD[(Audit trail<br/>sources cited)]
```

Defend (fill in):
- Why this approach for THIS client (the deciding axis): ...
- The single biggest cost lever and how you'd pull it: ...
- What would flip the recommendation (the Phase-2 mutation): ...
