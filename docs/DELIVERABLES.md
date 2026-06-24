# Deliverables — what a complete mb-04 PR contains

Your PR is reviewed by Codex + an instructor. It is graded on the **FDE bar**: did you scope
before building, and can you defend every decision with alternatives + costs? mb-04 is the
most analysis-heavy build — the deliverable is your **reasoning + cost model + recommendation**,
not GPU hours. A green happy path with no defensible recommendation is a FAIL.

Run `make validate-submission` (or `sh scripts/validate.sh --submission`) before opening the
PR. It mechanically checks most of the boxes below.

## Checklist

- [ ] **SCOPING.md filled** — every section answered with real numbers/assumptions, no
      template/TODO text. (If you didn't scope, you don't pass.)
- [ ] **Crux implemented** — `app/compare.py`: `rag_answer`, `specialized_answer`,
      `evaluate`, `recommend`. No `NotImplementedError` remains.
- [ ] **Contract tests green** — `make test` passes offline (`BEDROCK_OFFLINE=1`).
- [ ] **Real-Bedrock sanity** — with creds + `BEDROCK_OFFLINE` unset, both approaches answer
      the QA set and your accuracy/faithfulness numbers are real (offline numbers are
      plumbing-only — the fake embeddings + templated `complete` are not semantic).
- [ ] **THE DECISION ADR** — `docs/adrs/0003-rag-vs-finetune-decision.md` (you author it; the
      starter does NOT make the call). It must weigh: use case, **knowledge-update frequency**,
      citations/verifiability, accuracy/faithfulness, latency, implementation complexity, and
      **operational/API cost** — with Alternatives + costs, citing your cost model.
- [ ] **A cost model** — `recommend()` returns a non-empty `cost_model`, and your ADR shows
      the RAG-vs-fine-tune monthly comparison + the crossover volume (use `app/costs.py`,
      including the Provisioned-Throughput serving floor for a real fine-tune).
- [ ] **≥1 ADR beyond the template + EXAMPLE** — at minimum the decision ADR above. (The
      EXAMPLE ADR decides the *eval metric*, an adjacent decision — your decision ADR is new.)
- [ ] **Architecture diagram** — both views edited: (1) the side-by-side compare flow,
      (2) the as-if-production AWS deployment for the approach you recommend, with cost levers.
- [ ] **Teach-back notes** — in the PR: explain RAG vs fine-tune to a non-expert client in
      your own words (the "explain the why" gate).
- [ ] **Defend-your-design** — PR template's 3 bullets: biggest decision, rejected
      alternative, accepted cost.
- [ ] **Mutation readiness** — one sentence: does your recommendation hold if the KB changes
      hourly AND they need citations? (Sets up Phase 2.)
- [ ] **Attestation** — tests pass; you understand and can defend the recommendation.

## Definition of done

`scripts/validate.sh --submission` exits 0 **and** a human can ask you "RAG or fine-tune for
this client, and why — defend it against the alternative, with the cost crossover" and get a
defensible answer.
