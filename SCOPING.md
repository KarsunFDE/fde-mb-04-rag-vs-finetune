# SCOPING.md — mb-04 RAG vs Fine-Tune

> Scope-first gate (SPEC §6). Answered before any crux code was written.

## Data
- **Knowledge base:** 5 Markdown documents (~1 200 words total): `pricing.md` (plan tiers,
  add-ons), `product.md` (product overview, limits), `security.md` (SOC 2, encryption,
  compliance), `support.md` (SLAs, escalation procedures), `onboarding.md` (write key,
  event ingestion). All plain Markdown, no PDFs or structured schemas.
- **Corpus size:** 5 documents, ~1 200 words. A production knowledge base would likely
  be 100–500 documents (full product docs + release notes + runbooks).
- **How often does the knowledge change?** **Weekly** (config default: `KB_UPDATE_FREQUENCY=weekly`).
  Volatile facts (change quarterly or more often): pricing tiers and per-seat prices,
  product release version, uptime SLA percentages, SOC 2 certification type. The `pricing.md`
  file is explicitly tagged "VOLATILE SOURCE — prices change each quarter." Stable facts
  (rarely if ever change): AES-256 encryption at rest, 32 KB max event payload, 12-month
  audit-log retention, ESCALATE keyword for ticket escalation, write-key authentication.
  The QA set includes 7 volatile and 5 stable items — the volatile subset is the
  decisive diagnostic for the recommendation.
- **Labeled data:** Yes — 12 Q&A pairs with gold answers in `data/sample/qa_set.jsonl`.
  This is evaluable but insufficient for a real fine-tune job (typical Bedrock fine-tune
  requires ≥50–100 quality examples; realistic production corpus would need thousands).

## Volume / throughput
- **Expected query volume:** 500 queries/day (config default `QUERIES_PER_DAY=500`),
  ~0.006 QPS average. For planning purposes assume a 10× peak: ~5 QPS burst.
- **Latency budget:** 5 seconds per answer. Knowledge-base assistants tolerate multi-second
  waits; real-time chat (<1 s) would require streaming or a smaller model.
- **Does volume justify a fixed serving cost?** No. At 500 qpd the client is at <0.3% of
  the ~197 000 qpd crossover where fine-tune's Provisioned Throughput floor ($14 965/mo)
  amortizes against RAG's per-query variable cost. The volume is low and likely spiky
  (internal knowledge-base assistant pattern), which strongly favors RAG's pay-per-query
  model.

## Security / tenancy
- **Tenants:** Single tenant, `karsun-demo` (config default `DEFAULT_TENANT=karsun-demo`).
  The VectorStore pool-pattern (`tenant_id` column) supports multi-tenancy for future scale.
- **Credential handling:** Bedrock creds in `.env` (`.gitignore`d, not committed).
  IAM least-privilege: only `bedrock:InvokeModel` on the embedding + generation model ARNs.
- **PII in the KB:** The demo corpus contains no PII. In production, the knowledge base
  may contain client-confidential configuration data; all embeddings stay within the
  configured AWS region (`AWS_REGION=us-east-1`).
- **Citations / source attribution required:** Yes — desired for support and compliance
  scenarios. Operators want to know which document grounded each answer so stale or
  incorrect answers can be traced and corrected. This is a soft requirement here but would
  be hard for regulated industries (HIPAA, SOC 2 audits). The specialized/fine-tune path
  cannot satisfy it; RAG satisfies it natively via `Answer.sources`.

## Quality bar
- **Metric choice:** Two-tier (follows EXAMPLE ADR):
  - `token_f1` — always-on, deterministic, offline. Bag-of-words F1 vs gold answer.
    Gives partial credit; avoids punishing correct paraphrases.
  - `judge_score` — LLM-as-judge (judge_prompt → Bedrock → parse_judge_score).
    Scores correctness + faithfulness (RAG only, with context). Requires real Bedrock.
- **"Good enough" targets:**
  - Phase 1 (offline, plumbing): token_f1 > 0 on all items (any non-empty overlapping
    answer); judge_score is plumbing-only offline.
  - Production (real Bedrock): token_f1 ≥ 0.40 (stable items), judge_score ≥ 0.70 on
    stable items; RAG and specialized should diverge on volatile items (RAG stays current,
    specialized goes stale) — this gap is the primary qualitative deliverable.

## Constraints / cost

**Cost model at 500 queries/day using `app/costs.py` defaults:**

| Approach | Per-query cost | Monthly variable | Monthly fixed | **Monthly total** |
|----------|---------------|-----------------|---------------|-------------------|
| RAG | $0.005491 | $83.86 | $0.00 | **$83.86** |
| Fine-tune | $0.003000 | $45.79 | $14 971.40 | **$15 017.19** |

RAG is ~179× cheaper at this volume.

**Cost crossover:** Fine-tune becomes cost-competitive only at ~**197 000 queries/day**
(2.3 QPS sustained 24/7). This client is at <0.3% of that threshold.

**Fine-tune fixed floor breakdown:**
- Provisioned Throughput: $20.50/hr × 730 hr/mo = **$14 965.00/mo** (billed whether or
  not the model receives traffic — the feasibility wall)
- Re-train cost at weekly cadence (4×/mo): 200 000 training tokens × $0.008/1k × 4
  = **$6.40/mo** (negligible vs the serving floor, but compounds at higher update frequency)

**Team skills:** Engineering-only team, no ML expertise and no GPU compute. Real fine-tuning
on Bedrock requires curating a training dataset, managing a custom-model job, versioning
model checkpoints, and re-running the job every time the KB changes. RAG requires only
document ingestion and a vector store — all engineering work, no ML operations.

**Region / data residency:** us-east-1. No cross-region replication required for the demo;
a production deployment with data-residency requirements (EU, APAC) would select a Bedrock
region that supports both the embedding model (Titan v2) and the generation model (Claude 3.5
Sonnet).

## Assumptions + open questions

**Assumptions made to move forward:**
- Knowledge base is maintained as authoritative Markdown files; no structured DB or PDF.
- "Weekly" update frequency is the correct planning assumption (matches config default).
- 500 queries/day is the baseline; actual traffic may be lower (internal tool pattern).
- A production deployment would use OpenSearch Serverless or Bedrock Knowledge Bases in
  place of the local SQLite store; the cost model would add a vector-DB line (~$100–$500/mo
  for OpenSearch Serverless at this scale, still negligible vs the PT floor).
- Citations are desired but not yet a hard contractual requirement (treating as soft now,
  hard in Phase 2 mutation).

**Questions to ask the client before committing:**
1. Is source attribution (per-answer citation) a hard requirement for compliance/audit, or
   just nice-to-have? (If hard: fine-tune is already eliminated before any cost analysis.)
2. What is the realistic production query volume? (If it ever reaches 50k+ qpd, revisit.)
3. Are there data-residency or privacy constraints that affect which AWS region or model
   can be used?
4. How is the knowledge base maintained — who owns updating the Markdown files and at what
   cadence? (Frequent ad-hoc updates favor RAG even more strongly.)

---

### Your recommendation (the crux)
- **Leaning: RAG.** Single deciding axis: **knowledge-update frequency + citations requirement.**
  The KB changes weekly; a fine-tuned snapshot goes stale between re-trains; RAG re-reads
  the live document on every query and is never stale. Additionally, RAG provides per-answer
  source citations; the fine-tune path cannot.
- **Alternative rejected:** Fine-tune. Single concrete reason: the Bedrock Provisioned
  Throughput serving floor (~$14 965/mo) makes it unviable at 500 qpd, AND the weekly update
  cycle requires 4 re-trains/month — compounding both cost and staleness risk simultaneously.
- **Cost crossover:** ~197 000 queries/day before fine-tune becomes cost-competitive. This
  client is at <0.3% of that threshold.
- **What would flip this recommendation:** If all three conditions hold simultaneously — (a)
  the KB becomes static (no planned updates), (b) citation/source attribution is explicitly
  waived, AND (c) query volume exceeds 200 000 qpd — then fine-tune's lower per-query prompt
  cost would justify the serving floor. The Phase-2 mutation (hourly updates + hard citation
  requirement) makes RAG even more strongly dominant.
