# ADR-0003: RAG vs Fine-Tune — approach recommendation for Nimbus Analytics KB assistant

- **Status:** Accepted
- **Date:** 2026-06-26
- **Deciders:** Nicholas Griffin (FDE candidate)

## Context

A client (Nimbus Analytics internal team) wants an LLM that answers questions from their
product knowledge base: 5 Markdown documents (~1 200 words) covering pricing, product facts,
security posture, support SLAs, and onboarding. The KB updates **weekly** — prices and plan
limits change quarterly, the product version advances monthly, SLA figures and certification
status change as contracts and audits cycle.

Constraints (from SCOPING.md):
- **Volume:** ~500 queries/day (~0.006 QPS average). Low and likely spiky (internal tool).
- **Latency budget:** 5 seconds per answer.
- **Citations:** desired for support/compliance scenarios — operators need to know which
  document grounded each answer.
- **Team:** engineering-only, no ML expertise or GPU compute.
- **Cloud:** AWS Bedrock in us-east-1. No real fine-tune training job is run in this build;
  the specialized path is a documented few-shot stand-in, and the cost model captures what
  a real fine-tune would cost.

The key diagnostic: the QA set includes 7 volatile items (pricing, SLA, product version,
SOC 2 status) and 5 stable items. The volatile subset is where a stale fine-tuned snapshot
diverges from the live documents — this is the axis that decides the recommendation.

## Decision

**Recommend RAG** using Bedrock Titan Text Embeddings v2 (indexing) + Bedrock Claude 3.5
Sonnet (generation), with a SQLite-backed VectorStore for Phase 1 (production would use
OpenSearch Serverless or Bedrock Knowledge Bases).

At 500 queries/day with the token estimates modeled in `app/costs.py`:

| Approach | Per-query cost | Monthly variable | Monthly fixed | **Monthly total** |
|----------|---------------|-----------------|---------------|-------------------|
| RAG | $0.005491 | $83.86 | $0.00 | **$83.86** |
| Fine-tune | $0.003000 | $45.79 | $14,971.40 | **$15,017.19** |

Fine-tune is **~179× more expensive** at this volume. The crossover — where fine-tune's
cheaper per-query variable cost offsets the Provisioned Throughput floor — is at
**~197,000 queries/day** (2.3 QPS sustained 24/7). This client is at <0.3% of that threshold.

Three axes each independently justify RAG:

1. **Knowledge-update frequency** — KB changes weekly; fine-tune snapshot goes stale within
   its re-train window. RAG re-reads the live document on every query and is never stale.
2. **Citations** — RAG returns `Answer.sources` (retrieved doc_ids), a full audit trail.
   Fine-tune path returns `sources=[]` by design — knowledge is in the weights/exemplars,
   there is no document to cite.
3. **Cost** — the Provisioned Throughput floor makes fine-tune unviable at this volume.

## Alternatives considered

### Option A — Full fine-tune on Bedrock (real training job)

A custom model trained on the Nimbus corpus and served via Bedrock Provisioned Throughput.

**Pros:**
- Potentially faster per-query inference (no retrieval step, smaller context window).
- Domain-specific tone and vocabulary baked into weights without retrieval overhead.
- Lower per-query variable cost ($0.003 vs $0.005491) at high sustained volume.

**Cons / why rejected:**
- **Provisioned Throughput feasibility wall:** a custom Bedrock model can ONLY be served via
  Provisioned Throughput, billed **per hour whether or not it receives traffic** (~$20.50/hr
  × 730 hr/mo = $14,965/mo floor). At 500 qpd this floor is never amortized; the model
  would sit idle ~99.9% of the time while billing at the full rate.
- **Staleness:** with weekly KB updates, a fine-tuned model requires 4 re-trains/month.
  Each re-train resets the staleness clock; a fact that changes mid-cycle (e.g. an emergency
  price update) will produce a confidently wrong answer until the next re-train completes.
  The volatile QA subset (pricing, SLA, product version) quantifies this gap.
- **No citations:** fine-tuned weights carry no document provenance. `Answer.sources` is
  always `[]` — a hard blocker for any compliance or audit-trail requirement.
- **Engineering burden:** curating a training dataset, managing a custom-model job,
  versioning checkpoints, and re-triggering the job on every KB change requires ML operations
  expertise this team does not have. RAG requires only document ingestion (engineering work).
- **Training cost:** 200k training tokens × $0.008/1k × 4 re-trains/month = $6.40/mo.
  Negligible vs the $14,965 serving floor, but multiplies rapidly with update frequency
  (hourly updates → $4,608/mo in training costs alone — see Phase-2 mutation below).

### Option B — Hybrid (fine-tune for behavior + RAG for current facts)

A fine-tuned base that handles domain vocabulary/tone, plus a retrieval layer that injects
current volatile facts at query time.

**Pros:**
- Best of both worlds in principle: stable domain behavior from fine-tune, current volatile
  facts from retrieval.
- The fine-tune component can be trained once on stable facts and rarely retrained; only the
  RAG layer needs to stay current.

**Cons / why rejected (for this client at this scope):**
- Still requires Provisioned Throughput for the fine-tuned component — the $14,965/mo floor
  does not go away just because retrieval is added on top.
- Significantly higher implementation complexity: two models to version and operate, a
  routing layer to decide which path handles which query, two cost lines to monitor.
- The volatile/stable split in this corpus is not cleanly partitioned by document — `pricing.md`
  contains both volatile prices and stable plan structure. A hybrid would still need to
  retrieve the volatile facts, negating much of the advantage.
- At 500 qpd this complexity overhead is not justified. Hybrid becomes interesting when
  fine-tune's behavioral advantage is large (e.g. a domain with highly specialized jargon
  or strict formatting requirements) and volume is high enough to amortize the PT floor.
  Neither condition holds here.

### Option C — RAG with a smaller/cheaper embedding model

Use Titan Text Embeddings v1 (or a local embedding model) to reduce the per-query embedding
cost.

**Pros:**
- Reduces the embed line from ~$0.0000006/query to near-zero for a local model.
- No change to retrieval architecture.

**Cons / why rejected as a primary consideration:**
- The embedding cost is already negligible ($0.0000006 of a $0.005491 total per query).
  Optimizing it produces <0.01% savings and adds engineering complexity (model hosting,
  latency risk from local inference). Not the cost lever worth pulling here.
- Titan v2 is the baseline in the scaffold; no reason to deviate.

## Consequences / costs

**Gained:**
- Answers are always grounded in the current document — zero staleness regardless of update
  frequency.
- Every answer carries `Answer.sources` (doc_ids), enabling a full audit trail.
- Cost scales linearly with traffic (no fixed floor); at 500 qpd the monthly bill is ~$84.
- No ML expertise required; purely an engineering operational concern.
- The vector store (SQLite for Phase 1, OpenSearch Serverless for production) reflects KB
  changes on the next ingestion run — can be automated to run on every document commit.

**Accepted cost:**
- Every query re-pays the cost of the stuffed context (~1 200 input tokens). This is RAG's
  primary cost lever: at high volume, the per-query token bill grows linearly. At the
  crossover (~197k qpd), fine-tune becomes cheaper.
- Retrieval quality depends on embedding quality and chunk strategy. Bad chunking or
  mismatched embedding models can return irrelevant context, producing wrong answers even
  when the correct document is in the store. This is an operational risk RAG carries that
  fine-tune does not (fine-tune can't return irrelevant context — it just returns stale
  context, which is harder to detect).
- Latency includes a retrieval step (embed + VectorStore search) before generation.
  At this scale (SQLite, 5 docs) this is <50ms; at production scale (10k docs, OpenSearch
  Serverless) budget ~100–300ms for retrieval.

**Revisit trigger:**
- If the KB becomes static (no planned updates) AND citation requirements are explicitly
  waived AND volume exceeds ~200k qpd — then revisit fine-tune.
- If retrieval quality degrades (wrong documents retrieved, hallucinated answers despite
  correct corpus) — consider chunking strategy, hybrid BM25+vector retrieval, or reranking.

## Status notes

**Phase-2 mutation: does the recommendation hold if the KB changes hourly AND citations are
required on every answer?**

Yes — it strengthens. Hourly updates multiply the fine-tune cost dramatically:
`RETRAIN_RUNS_PER_MONTH["hourly"] = 720` re-trains/month. At 200k training tokens and
$0.008/1k, that adds $1,152/mo in training costs on top of the $14,965 serving floor.
More critically, a model re-trained hourly is stale for up to 59 minutes between runs —
unacceptable for pricing or SLA questions where a client may be making a purchase decision.

The hard citation requirement is a blocker the fine-tune path cannot satisfy by design
(no sources in weights). RAG satisfies it natively. Under hourly updates + hard citations:
- Fine-tune is eliminated on the citation axis alone (cannot cite).
- If citations could somehow be approximated, the cost would be ~$16k+/mo vs ~$84/mo for RAG.
- The volatile-subset eval score for the specialized path should show the staleness gap
  (lower accuracy on volatile items vs stable items) — this quantifies the risk in numbers.

RAG is the correct recommendation under Phase-1 constraints, and it becomes even more
strongly dominant under the Phase-2 mutation.
