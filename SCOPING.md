<!-- TEMPLATE --> <!-- delete this marker line once you have filled every section -->
# SCOPING.md — fill this BEFORE you write any crux code

> Scope-first gate (SPEC §6). The README says it plainly: **if you didn't scope, you don't
> pass.** Answer each prompt with concrete numbers and assumptions, not "TBD". Replace every
> `TODO`. `validate.sh --submission` checks this file is no longer template text.

## Data
- What is the knowledge base (formats, size, structure)? How big is the corpus? TODO
- **How often does the knowledge change?** Which facts are volatile (price, version, SLA) vs
  stable (procedures, definitions)? This is the dominant axis — be specific. TODO
- Is there labeled data (Q&A pairs) available to fine-tune on, or only documents? TODO

## Volume / throughput
- Expected query volume (queries/day, peak QPS)? Latency budget per answer? TODO
- Does the volume justify a fixed serving cost (fine-tune), or is it low/spiky (favors RAG)? TODO

## Security / tenancy
- Who are the tenants, how isolated? Where do Bedrock creds live? Any PII in the KB? TODO
- **Are citations / source attribution required** (regulated, compliance, audit)? This can be
  a hard blocker for the fine-tune path. TODO

## Quality bar
- Accuracy/faithfulness target? How will you measure it (which metric, why — see EXAMPLE ADR)? TODO
- What is "good enough" for Phase 1 vs what you'd raise for production? TODO

## Constraints / cost
- $ ceiling? Have you modeled RAG monthly vs fine-tune monthly (incl. the Provisioned-Throughput
  serving floor)? Where is the cost crossover by QPS? TODO
- Team skills: do you have ML expertise + compute for a real fine-tune, or engineering only? TODO
- Region / data-residency constraints? TODO

## Assumptions + open questions
- Assumptions you are making to move forward: TODO
- Questions you would ask the client before committing: TODO

---

### Your recommendation (the crux — state your leaning here, defend it in ADR-0003)
- Leaning: TODO (rag / specialized-fine-tune / hybrid) and the SINGLE deciding axis
- The alternative you'd reject and the one concrete reason: TODO
- The cost crossover (at what QPS does the cheaper option flip?): TODO
- What would FLIP your recommendation (sets up the Phase-2 mutation): TODO
