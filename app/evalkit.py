"""GIVEN — eval scoring helpers. Working code; do not modify for the crux.

These are the *building blocks* the candidate wires into `evaluate()`. The metric CHOICE
and the wiring are the candidate's (that decision is the EXAMPLE ADR's territory:
exact-match vs embedding-similarity vs LLM-as-judge). We hand them clean, deterministic
implementations of three common scorers so they don't burn time on string-munging — but
they must decide WHICH to use, justify it, and combine the signals into a score.

All three return a float in [0.0, 1.0]; higher == better.

  - exact_match(pred, gold)            : strict, normalized equality. Cheap, brittle.
  - token_f1(pred, gold)               : bag-of-words F1. Partial credit for overlap.
  - embedding_similarity(pred, gold, *, client)
                                        : cosine of Bedrock embeddings (offline-safe via the
                                          given fake embeddings). Robust to paraphrase, but a
                                          fluent-wrong answer can still score high.

For FAITHFULNESS / LLM-as-judge (the metric that actually catches hallucination), we give
`judge_prompt(...)` to build the judge prompt + `parse_judge_score(...)` to read its reply,
but the candidate must run it through `BedrockClient.complete` and decide whether/how to
weight it. (Offline, `complete` is a deterministic stub — judge scores are plumbing-only
offline, real numbers need real Bedrock.)
"""
from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .bedrock import BedrockClient

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — standard QA normalization."""
    return " ".join(_WORD_RE.findall(text.lower()))


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def exact_match(pred: str, gold: str) -> float:
    """1.0 iff normalized strings are equal, else 0.0. Cheap, deterministic, brittle."""
    return 1.0 if _normalize(pred) == _normalize(gold) else 0.0


def token_f1(pred: str, gold: str) -> float:
    """Bag-of-words F1 between prediction and gold. Partial credit for word overlap.

    A pragmatic middle ground between exact-match and embedding similarity: deterministic,
    offline, no extra model call, but rewards getting the key terms right.
    """
    p, g = _tokens(pred), _tokens(gold)
    if not p or not g:
        return 1.0 if p == g else 0.0
    common: dict[str, int] = {}
    pred_counts: dict[str, int] = {}
    for t in p:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    gold_counts: dict[str, int] = {}
    for t in g:
        gold_counts[t] = gold_counts.get(t, 0) + 1
    overlap = 0
    for tok, c in pred_counts.items():
        overlap += min(c, gold_counts.get(tok, 0))
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def embedding_similarity(pred: str, gold: str, *, client: "BedrockClient") -> float:
    """Cosine similarity of the Bedrock embeddings of `pred` and `gold`, clamped to [0,1].

    Offline-safe: uses the deterministic fake embeddings, so it runs in tests — but those
    are NOT semantic, so offline numbers are plumbing signals, not quality. Real Titan
    embeddings make this a robust, paraphrase-tolerant scorer.
    """
    vp, vg = client.embed_text([pred, gold])
    dot = sum(a * b for a, b in zip(vp, vg))
    np_ = math.sqrt(sum(a * a for a in vp)) or 1.0
    ng = math.sqrt(sum(b * b for b in vg)) or 1.0
    cos = dot / (np_ * ng)
    return max(0.0, min(1.0, cos))


def judge_prompt(question: str, answer: str, gold: str, context: str | None = None) -> str:
    """Build an LLM-as-judge prompt for correctness + (if context given) faithfulness.

    The candidate sends this to `BedrockClient.complete` and reads the reply with
    `parse_judge_score`. Including `context` (the retrieved sources) lets the judge score
    FAITHFULNESS — whether the answer's claims are supported by the sources — which is the
    metric that distinguishes "fluent" from "trustworthy" and the one only RAG can support.

    Note the trailing "ANSWER: <score>" convention: the offline `complete` stub echoes the
    text after "ANSWER:", so candidates can smoke-test the parser offline.
    """
    ctx_block = f"\nSOURCES:\n{context}\n" if context else ""
    return (
        "You are a strict grader. Score the candidate answer from 0.0 to 1.0 for "
        "correctness versus the reference"
        + (" and faithfulness to the SOURCES" if context else "")
        + ". Reply with only a number.\n"
        f"QUESTION: {question}\n"
        f"REFERENCE: {gold}\n"
        f"{ctx_block}"
        f"CANDIDATE: {answer}\n"
        "ANSWER: "
    )


def parse_judge_score(reply: str) -> float:
    """Extract a [0,1] float from a judge reply; return 0.0 if none found."""
    m = re.search(r"(\d+(?:\.\d+)?)", reply)
    if not m:
        return 0.0
    try:
        val = float(m.group(1))
    except ValueError:
        return 0.0
    if val > 1.0:  # tolerate a 0-100 style reply
        val = val / 100.0
    return max(0.0, min(1.0, val))
