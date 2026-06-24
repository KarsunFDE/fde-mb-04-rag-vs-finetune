# REQUIREMENTS — mb-04 RAG vs Fine-Tune

Real-world framing: a client wants an LLM that **answers from THEIR knowledge base**. You must
implement BOTH approaches, evaluate them, and deliver a defensible recommendation. Treat it as
production. Two phases — Phase 1 is this cycle's buildable ask; Phase 2 is the
deployment-readiness arc for those who advance. Read both now so you see the whole shape.

This is the most **analysis-heavy** of the four builds: the grade is on your reasoning, your
cost model, and your recommendation — NOT on training a model on a GPU.

---

## Phase 1 — buildable ask (this cycle, interview-prep)

Implement the crux in `app/compare.py` so BOTH approaches answer the sample QA set, both are
evaluated, and you produce a cost-grounded recommendation. Production-grade *reasoning* is
required even though execution is local.

### Functional requirements
- **R1 — RAG path.** `rag_answer(question, *, store)` retrieves from the given store, stuffs
  context into a grounded prompt, generates via Bedrock, and returns an `Answer` with
  `approach == "rag"` and **non-empty `sources`** (it retrieved, so it can cite — the audit
  trail / faithfulness handle). You own retrieval (k) + the prompt.
- **R2 — Specialized ("fine-tune-style") path.** `specialized_answer(question)` answers
  WITHOUT retrieval via a few-shot / prompt-specialization / documented small-adapter mock,
  returning an `Answer` with `approach == "specialized"` and **`sources == []`** (it cannot
  cite). Pair it with the real-fine-tune cost model (`app/costs.py`). No GPU.
- **R3 — Evaluate.** `evaluate(approach, qa_set)` scores an approach over the labeled QA set:
  an accuracy/faithfulness metric (you choose + defend — see the EXAMPLE ADR), `avg_latency_ms`,
  `cost_per_query_usd` (from `app/costs.py`), and a per-item audit trail. `n == len(qa_set)`.
- **R4 — Recommend.** `recommend(reports)` weighs the axes — use case, **knowledge-update
  frequency**, citations/verifiability, accuracy/faithfulness, latency, implementation
  complexity, operational/API cost — and returns a `Decision` with a non-empty **`cost_model`**
  (a recommendation with no cost basis is a FAIL) and an axis-naming `rationale`.

### Acceptance bar
- `make test` is green offline (`BEDROCK_OFFLINE=1`) — contract tests in
  `tests/test_contract.py` define done. (Offline they assert plumbing, not semantic quality.)
- With real Bedrock creds, both approaches answer the QA set and your accuracy/faithfulness
  numbers are real. The **volatile** QA subset should expose the specialized path going stale
  while RAG (re-reading the doc) stays current.
- **Defensible reasoning (graded):** a filled `SCOPING.md`, the **decision ADR**
  (`docs/adrs/0003-rag-vs-finetune-decision.md`, you author it) with alternatives + costs +
  the cost crossover, and both architecture-diagram views. A working pipeline you cannot
  defend is a FAIL (SPEC §0).

### Constraints
- Local-only execution; the only cloud dependency is Bedrock. Python 3.11+. Pinned deps.
- No GPU / no real fine-tune training — the specialized path is a documented stand-in, and the
  fine-tune side is a **cost/feasibility model**, not a training job.

---

## Phase 2 — deployment-readiness (for those who advance)

The follow-ups, baked in now so you see the whole arc. Each names the artifact that proves it.

### Mutation drill — the constraint change that tests your recommendation
> Mid-design constraint change: **the knowledge base now changes HOURLY, AND the client now
> requires CITATIONS on every answer.** Does your recommendation still hold?

Address: hourly updates make a fine-tuned snapshot stale within the hour and multiply re-train
cost (the `kb_update_frequency` knob → re-train runs/month); a hard citation requirement is a
blocker the specialized path **cannot** satisfy (no sources in the weights). Re-run eval on the
**volatile** subset to quantify the staleness gap. **Proves it:** an updated decision ADR (does
RAG/hybrid harden, or does anything flip?) + the re-run volatile-subset eval.

### Eval + observability
Add a **continuous eval harness** and **instrumentation** to the Phase-1 system:
- **Continuous eval harness:** the QA set runs on a schedule / on every KB change, not once.
  **Proves it:** the harness + how it's triggered.
- **Answer-faithfulness / hallucination metric:** per-answer faithfulness (are the claims
  supported by the retrieved sources?) — the metric that catches hallucination, computable only
  for RAG. **Proves it:** the metric + sample scores on the QA set.
- **Cost-per-query dashboard:** live $/query for the deployed approach, broken into embed /
  input / output (and the fixed serving floor if fine-tuned). **Proves it:** the metrics list +
  sample output.
- **Audit trail of sources cited:** an append-only record of which doc(s) grounded each answer,
  when, for which tenant — so a result is explainable after the fact. **Proves it:** the audit
  record shape + where it's written.

### Phase-2 artifacts summary
| Item | Artifact that proves it |
|------|-------------------------|
| Hourly-update + citations mutation | updated decision ADR + re-run volatile-subset eval |
| Continuous eval harness | harness + trigger description |
| Faithfulness / hallucination metric | metric + sample scores |
| Cost-per-query dashboard | metrics list + sample output |
| Audit trail of sources cited | audit record schema + write location |
