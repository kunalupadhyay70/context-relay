# ContextRelay

**Provider-agnostic conversational state that remains consistent when the model changes.**

ContextRelay is an LLM state-management and context-reconstruction system. It
extracts durable project knowledge from a conversation, stores that knowledge as
versioned keyed state, and reconstructs an auditable context packet for whichever
model handles the next turn.

It is designed around a failure that ordinary chat-history replay does not solve:
project decisions change over time, context windows are finite, and a newly
selected provider has no access to another provider's hidden session state.

## Why this exists

Consider a long engineering conversation:

1. The team initially chooses MongoDB.
2. Forty messages later, it switches to PostgreSQL.
3. The user then changes the active model from Gemini to Mistral.
4. The earlier MongoDB discussion has fallen outside the recent-message window.

A transcript-only system either forgets the decision, sends an increasingly
expensive transcript, or exposes both values without explaining which one is
current. ContextRelay instead maintains a stable slot:

```text
datastore.primary
  MongoDB     -> SUPERSEDED
  PostgreSQL  -> ACTIVE
```

Before the provider switch, the latest conversation window is extracted. The
incoming model receives the active decision, its reasoning, the rejected
alternative, relevant project artifacts, and an explicit description of any
omitted dialogue.

This is not a wrapper around multiple chat APIs. The core problem is preserving
consistent, inspectable state across model and context-window boundaries.

## Measured results

The repository includes a held-out, offline context-reconstruction benchmark:
18 unique questions across three token-budget conditions, producing 54
question-budget evaluations.

| Metric | Keyed memory | Recent dialogue only |
|---|---:|---:|
| Overall context recall | **66.7% (36/54)** | 50.0% (27/54) |
| Current-state recall | **83.3% (20/24)** | 79.2% (19/24) |
| Long-range recall | **41.7% (10/24)** | 33.3% (8/24) |
| Superseded-history recall | **100% (6/6)** | 0% (0/6) |

That is a **16.7 percentage-point improvement** in overall context recall over
the bounded recent-dialogue baseline. The benchmark report, per-question
evidence, budget allocation, and category totals are committed in
[`results/retention_heldout.json`](results/retention_heldout.json).

The benchmark deliberately isolates context construction: memory is pre-seeded
from ground truth, then both strategies receive the same token constraints. It
measures whether the correct evidence reaches the model, not final-answer quality
or end-to-end extraction accuracy.

Current offline verification:

```text
1396 passed, 42 live/credential-dependent checks skipped
```

Network access is opt-in during tests. SDK response-shape tests construct real
vendor objects while stubbing only transport, so dependency field changes can be
caught without billable requests.

## System design

```mermaid
flowchart LR
    UI["Streamlit chat and inspector"] --> ENGINE["Turn engine"]
    ENGINE --> DB[("SQLite state and audit log")]
    ENGINE --> BUILDER["Context packet builder"]
    DB --> BUILDER

    BUILDER --> REGISTRY["Provider registry"]
    REGISTRY --> ADAPTER["Selected provider adapter"]
    ADAPTER --> MODEL["LLM API or local model"]
    MODEL --> ENGINE

    ENGINE --> EXTRACT["Durable-memory extraction"]
    EXTRACT --> STORE["Validated atomic memory store"]
    STORE --> DB

    DB --> INSPECTOR["Packet, memory, artifact and token inspection"]
    INSPECTOR --> UI
```

### One chat turn

1. Append the user message to the conversation log.
2. Load project preferences, active memory, focused artifacts, and dialogue.
3. Allocate the configured token budget across context sections.
4. Build a provider-neutral system string and native role-tagged turns.
5. Let the selected adapter translate the request into its SDK-specific shape.
6. Persist the assistant response and the exact context packet used for the call.
7. Extract durable memory every ten messages and immediately before a provider
   switch.

The dialogue is not flattened into the system prompt. It remains a native turn
list for provider prompt caching and role semantics, while `rendered_text` stores
the complete audit representation.

## Core design decisions

### Keyed state instead of a rolling summary

Each memory occupies a semantic slot such as `datastore.primary`,
`deploy.target`, or `response.style`. The extractor sees the current active keys
and must reuse a key when a new statement changes the same slot.

Memory types are explicit:

- `DECISION`
- `CONSTRAINT`
- `FACT`
- `PREFERENCE`
- `OPEN_QUESTION`
- `TASK`

Memory lifecycle states are also explicit:

- `ACTIVE`
- `SUPERSEDED`
- `RESOLVED`
- `RETRACTED`

Writing a different value to an occupied key creates a new row and points the
old row at its replacement. Writing the same value is idempotent. Nothing is
silently overwritten or deleted.

### Extraction and storage fail independently

The LLM extraction boundary accepts a strict JSON array, validates every item,
limits runaway output, and applies the entire result in one transaction. If an
extraction is malformed, the chat turn remains usable and memory stays at its
last valid state.

The extraction window contains 14 messages and runs every 10 messages, creating
a small overlap for decisions that cross a window boundary. Idempotent keyed
upserts make reprocessing the overlap safe.

### Provider details stop at the adapter boundary

The core application uses a four-method provider contract:

```python
class Provider(Protocol):
    def complete(self, messages, system=""): ...
    def count_tokens(self, text): ...
    def limits(self): ...
    def available(self): ...
```

Adapters absorb differences in role naming, system-prompt placement, message
alternation, SDK response objects, usage fields, token-count support, and error
types. A structural test scans the non-provider code and fails if a vendor name
leaks across this boundary.

Adding another provider requires one adapter module and one registry import; the
database, memory system, packet builder, engine, and UI remain unchanged.

### Token budgeting is explicit

The default 24,000-token packet budget is divided between project context,
versioned artifacts, recent dialogue, active memory, and safety slack. Unused
memory or artifact allocation cascades into dialogue.

Providers that expose a counting endpoint report an exact count. Other adapters
report an estimate, and the builder adds a 15% safety margin. Section-level
token attribution is derived from one total count instead of issuing a separate
network request for every section.

`last_k` shrinks the dialogue window until the packet fits or reaches one
exchange. `full_transcript` is the unbounded control condition; the inspector
flags it when it exceeds the configured budget.

### Every generated context is inspectable

One `context_packets` row is saved for every successful turn. It records:

- Strategy and budget
- Fully rendered context
- Total and per-section token counts
- Selected memory IDs
- Selected artifact-version IDs
- Packet build time

The UI exposes the rendered packet, current and superseded memory, key-reuse
rate, artifact versions, budget usage, and section allocation. This makes a bad
answer diagnosable as a retrieval, extraction, budgeting, or provider problem.

## Data model

| Table | Responsibility |
|---|---|
| `projects` | Project identity and stable preferences |
| `conversations` | Independent dialogue threads within a project |
| `messages` | Append-only user, assistant, and system turns |
| `memory_items` | Keyed state, lifecycle status, provenance, and supersession links |
| `artifacts` | Versioned project files with one focus state per path |
| `context_packets` | Per-turn reconstruction and token audit trail |

SQLite foreign keys protect ownership relationships, and the hot memory lookup
is indexed by `(project_id, key, status)`. Domain writes use parameterized SQL;
multi-row memory application commits or rolls back as one operation.

## Context packet shape

A packet is composed in a stable order. Stable project content appears early,
while active decisions and the current task appear near the end where they are
less likely to be ignored.

```text
[PREAMBLE]
You are resuming work already in progress...

[PROJECT]
ContextRelay

[COVERAGE]
Verbatim from msg 81; 80 earlier messages are not included.

[ARTIFACTS]
--- architecture.md ---
...

[ACTIVE DECISIONS]
- datastore.primary: Primary datastore is PostgreSQL
    why: Relational queries are now required.
    rejected: MongoDB - no longer matches the data model.

[CURRENT TASK]
- release.demo: Deploy the public demonstration
```

The coverage statement is intentional: when dialogue has been omitted, the
model is told that its context is partial instead of being allowed to assume it
has seen the entire conversation.

## Provider support

Seven adapters are registered: six real integrations and one deterministic
offline adapter.

| Adapter | Runtime | Configuration | Hosted-demo allowlist |
|---|---|---|---:|
| `claude` | Anthropic API | `ANTHROPIC_API_KEY` | No |
| `gemini` | Google GenAI API | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | Yes |
| `groq` | Groq API | `GROQ_API_KEY` | Yes |
| `mistral` | Mistral API | `MISTRAL_API_KEY` | Yes |
| `openrouter` | OpenRouter API | `OPENROUTER_API_KEY` | Yes |
| `ollama` | Local OpenAI-compatible endpoint | Running Ollama daemon | No |
| `mock` | Fully offline | None | No live hosted demo |

The mock adapter performs deterministic context lookup rather than returning a
constant response. It exercises the full orchestration and estimated-token path
without credentials or network access.

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/kunalupadhyay70/context-relay.git
cd context-relay

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
streamlit run relay/app.py
```

No API key is required for the offline `mock` adapter. Configured live adapters
become selectable automatically; unconfigured adapters remain visible but are
labelled as unavailable.

## Verification

Run the offline suite:

```bash
pytest
```

Opt into credential-dependent provider calls:

```bash
RELAY_LIVE_TESTS=1 pytest
```

Run the provider correctness report:

```bash
python scripts/verify_live.py --provider gemini
```

Reproduce the offline context-retention benchmark:

```bash
python scripts/measure_context_retention.py --heldout --audit
```

The test suite covers schema round-trips, transaction rollback, supersession,
strict extraction parsing, golden extraction fixtures, provider conformance,
real SDK response shapes, prompt normalization fuzzing, packet invariants,
budget enforcement, artifact versioning, public-provider safety, authentication,
turn limits, and cross-session isolation.

## Public-demo mode

`RELAY_PUBLIC=true` changes the application boundary:

- A configured shared password is required before database creation.
- Each browser session receives an isolated in-memory SQLite database.
- A configurable per-session turn cap limits API exposure.
- Only an explicit cloud-provider allowlist can be invoked.
- A second allowlist check runs immediately before the provider call.

This is demonstration hardening, not full multi-user identity management. Local
mode remains file-backed and persistent.

## Deployment

The included `Dockerfile` builds a Python 3.12 slim image and runs Streamlit on
the platform-provided `PORT`. `render.yaml` declares the web service, health
check, non-secret configuration, and externally managed secrets.

```bash
docker build -t context-relay .
docker run --env-file .env -p 8501:8501 context-relay
```

## Repository layout

```text
relay/
  app.py                 Streamlit chat, inspector and public-demo boundary
  engine.py              Turn orchestration and extraction scheduling
  db.py                  Six-table schema, migrations and query helpers
  models.py              Provider-neutral domain dataclasses
  auth.py                Constant-time public-demo password verification
  limits.py              Public-session usage limits
  providers/             Registry, protocol, normalization and adapters
  memory/
    extract.py           Durable-state extraction and strict parsing
    store.py             Keyed upsert, supersession and resolution
  context/
    builder.py           Budgeted packet assembly and persistence
    render.py            Stable section and audit rendering
tests/                    Offline, SDK-shape, fuzz and invariant tests
scripts/                  Live verification and benchmark commands
experiments/              Development and held-out conversations
results/                  Committed benchmark reports
```

## Trade-offs and non-goals

- **Structured state, not vector RAG.** ContextRelay models mutable project
  decisions and preferences. It does not perform embedding-based document
  search; that is a different retrieval problem.
- **SQLite, not distributed storage.** The current design favors a small,
  inspectable deployment. A multi-instance service would move persistence and
  transaction boundaries to a shared database.
- **Synchronous extraction.** Extraction is simple and deterministic to reason
  about, but a high-throughput service would move it to a durable background
  job with retries and idempotency keys.
- **Graceful stale memory.** Extraction failures do not terminate chat. The
  trade-off is that memory can remain stale until the next successful pass.
- **Shared-password demo gate.** The public deployment protects provider quota;
  it is not intended to replace user accounts, authorization, or billing.

These constraints are deliberate: the project focuses on the correctness and
observability of conversational state rather than hiding that problem behind a
larger framework.
