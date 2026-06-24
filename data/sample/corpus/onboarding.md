# Nimbus Analytics — Onboarding Guide

How a new workspace gets up and running. These steps are stable across releases — a good
candidate for fine-tuned "how do I" behavior, since the procedure rarely changes.

## First steps (stable)

1. Create a workspace and invite teammates from Settings → Members.
2. Install an SDK (JavaScript, iOS, Android, or Python) and initialize it with your
   workspace write key.
3. Send a test event and confirm it appears in the Live View within a few seconds.
4. Define your first funnel from the Funnels tab to start measuring conversion.

## Key concepts (stable)

- An **event** is a single user action (e.g. "Signed Up", "Purchased").
- A **property** is a key/value attached to an event or user (e.g. plan = "growth").
- A **cohort** is a saved group of users matching a behavioral definition.
- The **write key** authenticates event ingestion; the **read key** authenticates the query
  API. Treat both as secrets.

## Common pitfalls (stable)

- Events sent before the SDK finishes initializing are dropped — await initialization.
- Property names are case-sensitive; "Plan" and "plan" are different properties.
