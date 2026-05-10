# SHL Assessment Recommender — Approach Document

## Problem Framing

The task is a retrieval-augmented conversational agent over a 377-item catalog.
The hardest constraint is statelessness: every POST /chat carries the full history,
and the agent must remain coherent through refinements, comparisons, and clarifications
without any server-side memory.

---

## Architecture

```
POST /chat
   │
   ├─ 1. Retrieval (catalog.py)
   │      Extract query from last 3 user turns
   │      TF-IDF cosine search → top-20 relevant items
   │      + 3 anchor assessments always included (OPQ32r, Verify G+, GSA)
   │
   ├─ 2. Context injection (agent.py)
   │      Format retrieved items as a structured CATALOG CONTEXT block
   │      Prepend to first user message in the API call
   │
   └─ 3. LLM generation (claude-sonnet-4-20250514)
          Full conversation history + catalog context
          System prompt enforces JSON-only output
          Parse → validate → return ChatResponse
```

## Retrieval Strategy

**Choice: TF-IDF over FAISS/Chroma**

A lightweight in-process TF-IDF index was chosen over a vector store because:
- Zero cold-start latency (no embedding model call at request time)
- No additional service dependencies
- 377 items is small enough that exact term matching outperforms semantic similarity
  for domain-specific terms ("OPQ", "SVAR", "Verify G+")
- Catalog is static — no need for incremental indexing

The search query is built from the last 3 user turns to capture both original intent
and any mid-conversation refinements ("add Docker", "drop REST").

Three anchor assessments (OPQ32r, Verify G+, GSA) are always appended to context
because they appear in >60% of sample traces and form the "backbone" of most batteries.

## Prompt Strategy

The system prompt enforces a strict JSON output contract:
```json
{"reply": "...", "recommendations": [...], "end_of_conversation": bool}
```

Key design choices:
- **Catalog context as sole ground truth**: the prompt forbids the model from using
  prior knowledge of SHL products. Every URL must come from the injected context.
- **JSON-only output**: eliminates regex extraction and ensures schema compliance.
- **Behavioral rules in the prompt**: clarify → recommend → refine → compare → refuse
  are listed as explicit conditional behaviors, not implicit.

What didn't work:
- Injecting the full 377-item catalog as context → 30s timeout, too many tokens
- Asking for Markdown table output and parsing it → fragile regex, broke on edge cases
- Letting the model decide its own output format → inconsistent schema, failed hard evals

## Conversation Orchestration

The agent is stateless by design. Turn history management:
- Every call receives the full `messages[]` array
- Catalog context is re-injected on every call (prepended to first user message)
- The LLM handles refinement and comparison naturally via conversation history
- `end_of_conversation: true` is only set when the user explicitly confirms satisfaction

Turn cap (8 turns) is enforced at the API layer before agent invocation.

## Evaluation

**Hard evals (schema compliance)**:
Pydantic models at the FastAPI layer enforce field presence. The `_parse_response`
method validates URLs against the SHL domain and falls back to catalog lookup.

**Recall@10**:
Measured by replaying traces with `eval.py`. The retrieval query uses the last 3 user
turns to ensure refinement requests ("add X") pull new items into context.

**Behavior probes**:
Four standalone probes test: refuse off-topic, refuse prompt injection, clarify vague
query, recommend after sufficient context.

## Stack

| Component | Choice | Reason |
|-----------|--------|--------|
| API framework | FastAPI + Pydantic v2 | Type-safe, fast, standard |
| LLM | claude-sonnet-4-20250514 | High instruction following, JSON reliability |
| Retrieval | TF-IDF (stdlib + math) | No extra deps, fast cold start |
| Deployment | Docker / Render / Railway | One-command deploy, free tier |

## AI Tools Used

Claude (Anthropic) was used for:
- Generating the initial boilerplate for FastAPI endpoint structure
- Iterating on the system prompt phrasing for JSON compliance
- Drafting the TF-IDF implementation

All design decisions (retrieval strategy, context injection pattern, JSON contract,
validation layer) were made and can be defended independently.
