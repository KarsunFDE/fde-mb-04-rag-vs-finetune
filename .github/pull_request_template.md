<!-- mb-04 RAG-vs-fine-tune submission PR. Fill EVERY section — Codex + an instructor review this. -->

## Scope
- [ ] `SCOPING.md` is filled (real numbers, no template/TODO text).
- One-line summary of the scope you settled on: ...

## Defend your design (3 bullets)
- **Biggest decision:** (RAG vs specialized/fine-tune vs hybrid — and the deciding axis) ...
- **Alternative you rejected** and the one concrete reason: ...
- **Cost you knowingly accepted:** (e.g. RAG's per-query context tokens, or the fine-tune
  serving floor) ...

## Teach-back — explain the crux to a non-expert client
In your own words (no jargon dump): what is the difference between **RAG** and
**fine-tuning**, why does **how often the knowledge changes** push you toward one of them, and
why can only RAG **cite its sources**? ...

## The recommendation + cost crossover
- Recommended approach: ... (rag / specialized-fine-tune / hybrid)
- The cost comparison you based it on (RAG monthly vs fine-tune monthly, incl. the
  Provisioned-Throughput serving floor) and the **crossover QPS**: ...
- Link to your decision ADR: `docs/adrs/0003-rag-vs-finetune-decision.md`

## Mutation readiness
One sentence — does your recommendation hold if the **KB changes hourly AND citations are
required**? What flips, if anything? (Sets up Phase 2.) ...

## Attestation
- [ ] `make test` passes offline (`BEDROCK_OFFLINE=1`).
- [ ] I confirmed real accuracy/faithfulness numbers with real Bedrock creds.
- [ ] I authored `docs/adrs/0003-rag-vs-finetune-decision.md` with alternatives + costs and
      edited both diagram views.
- [ ] I understand and can defend the recommendation I submitted.
