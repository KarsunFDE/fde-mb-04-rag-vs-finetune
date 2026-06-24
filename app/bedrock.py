"""GIVEN — thin AWS Bedrock wrapper. Working code; do not modify for the crux.

Exposes the calls the crux needs (`embed_text`, `complete`) and degrades gracefully:

* No AWS creds present  -> raises a clear, actionable error.
* BEDROCK_OFFLINE=1      -> returns DETERMINISTIC fakes (hash-seeded embeddings + a
  templated `complete`) so the whole compare/eval pipeline + contract tests run with zero
  creds and zero token spend.

Why a *templated* offline `complete` (and not just an echo): mb-04 scores generated answers
against a gold QA set, so the eval plumbing needs `complete()` to return something that
varies deterministically with the prompt AND can plausibly contain the gold string when the
right context is stuffed in. Offline mode therefore:
  - looks for an "ANSWER:" hint line in the prompt and echoes it, else
  - echoes the most relevant-looking line of any retrieved context block, else
  - falls back to a deterministic templated stub.
This is NOT a real model — it exists so candidates can wire + run `evaluate()` offline. Real
faithfulness/accuracy numbers require real Bedrock, exactly like the offline embeddings.

Titan Text Embeddings V2 request body shape (verified against the AWS model card):
    {"inputText": "...", "dimensions": 256|512|1024, "normalize": true}
Response body shape:
    {"embedding": [float, ...], "inputTextTokenCount": int}
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct

from .config import Settings, get_settings

_SETUP_HINT = "see README §Setup"


class BedrockCredentialsError(RuntimeError):
    """Raised when a real Bedrock call is attempted without usable credentials."""


def _hash_seeded_vector(text: str, dims: int) -> list[float]:
    """Deterministic, unit-normalized pseudo-embedding for offline mode.

    Expands a SHA-256 digest of `text` into `dims` floats via successive hashing,
    centers them, then L2-normalizes so the vector lives on the unit sphere — exactly
    what `normalize: true` would give from Titan, so cosine == dot product downstream.
    """
    vals: list[float] = []
    counter = 0
    seed = text.encode("utf-8")
    while len(vals) < dims:
        digest = hashlib.sha256(seed + struct.pack(">I", counter)).digest()
        for i in range(0, len(digest), 4):
            (u,) = struct.unpack(">I", digest[i : i + 4])
            vals.append(u / 0xFFFFFFFF - 0.5)
            if len(vals) >= dims:
                break
        counter += 1
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


def _offline_complete(prompt: str, system: str | None) -> str:
    """Deterministic, dependency-free stand-in for a real LLM completion.

    Designed so the eval harness can run end-to-end offline:
      1. If the prompt carries an explicit "ANSWER:" hint, echo what follows it.
      2. Else, if the prompt contains a "CONTEXT:" / retrieved block, echo the context
         line that shares the most words with the question — a crude but deterministic
         "answer from the sources" so a RAG path can plausibly surface the gold answer.
      3. Else fall back to a templated stub of the question.
    Same prompt -> same output, always.
    """
    # 1) explicit answer hint
    m = re.search(r"ANSWER:\s*(.+)", prompt)
    if m:
        return m.group(1).strip()

    # pull the question (best-effort) for word-overlap scoring
    qm = re.search(r"(?:QUESTION|Q):\s*(.+)", prompt)
    question = qm.group(1).strip() if qm else prompt.strip().splitlines()[-1]
    q_words = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 3}

    # 2) answer from the most-overlapping context line, if any context is present
    ctx_match = re.search(r"(?:CONTEXT|SOURCES?):(.*)", prompt, re.DOTALL)
    if ctx_match:
        best_line, best_score = "", -1
        for line in ctx_match.group(1).splitlines():
            stripped = line.strip(" -•\t")
            if not stripped:
                continue
            line_words = {w for w in re.findall(r"[a-z0-9]+", stripped.lower()) if len(w) > 3}
            overlap = len(q_words & line_words)
            if overlap > best_score:
                best_line, best_score = stripped, overlap
        if best_line and best_score > 0:
            return best_line

    # 3) templated fallback
    return f"[OFFLINE answer] Based on available information: {question[:160]}"


def _has_aws_creds() -> bool:
    import os

    if os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"):
        return True
    if os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        return True
    # Fall back to the boto3 default credential chain (profiles, SSO, instance role).
    try:
        import boto3

        return boto3.Session().get_credentials() is not None
    except Exception:
        return False


class BedrockClient:
    """Minimal Bedrock client. Construct once and reuse across the pipeline."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._runtime = None  # lazy boto3 client

    # -- embeddings -------------------------------------------------------------
    def embed_text(self, texts: list[str], dims: int | None = None) -> list[list[float]]:
        """Embed a list of texts -> list of vectors, each of length `dims`.

        Titan v2 embeds one `inputText` per call, so this loops. In OFFLINE mode it
        returns deterministic hash-seeded vectors instead of calling AWS.
        """
        dims = dims or self.settings.embed_dims
        if self.settings.bedrock_offline:
            return [_hash_seeded_vector(t, dims) for t in texts]

        if not _has_aws_creds():
            raise BedrockCredentialsError(
                "BEDROCK creds missing and BEDROCK_OFFLINE!=1 — cannot embed. "
                f"Set AWS creds or export BEDROCK_OFFLINE=1 ({_SETUP_HINT})."
            )
        runtime = self._get_runtime()
        out: list[list[float]] = []
        for text in texts:
            resp = runtime.invoke_model(
                modelId=self.settings.embed_model,
                body=json.dumps(
                    {"inputText": text, "dimensions": dims, "normalize": True}
                ),
            )
            payload = json.loads(resp["body"].read())
            out.append(payload["embedding"])
        return out

    # -- LLM completion (the generation step both compare paths call) -----------
    def complete(self, prompt: str, system: str | None = None) -> str:
        """Generate an answer for `prompt`. Returns a deterministic stub offline.

        Both `rag_answer` (stuff retrieved context into the prompt) and
        `specialized_answer` (few-shot / prompt-specialization) call this. Offline mode
        returns a templated answer so `evaluate()` can score the plumbing without creds —
        see `_offline_complete`. Real quality requires real Bedrock.
        """
        if self.settings.bedrock_offline:
            return _offline_complete(prompt, system)
        if not _has_aws_creds():
            raise BedrockCredentialsError(
                f"BEDROCK creds missing — cannot complete() ({_SETUP_HINT})."
            )
        runtime = self._get_runtime()
        messages = [{"role": "user", "content": [{"text": prompt}]}]
        kwargs = {"modelId": self.settings.llm_model, "messages": messages}
        if system:
            kwargs["system"] = [{"text": system}]
        resp = runtime.converse(**kwargs)
        return resp["output"]["message"]["content"][0]["text"]

    def _get_runtime(self):
        if self._runtime is None:
            import boto3

            self._runtime = boto3.client(
                "bedrock-runtime", region_name=self.settings.aws_region
            )
        return self._runtime
