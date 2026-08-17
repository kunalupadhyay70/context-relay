# ContextRelay — Interview Preparation Guide

> Internal study document. Not a README. Not marketing copy.
> Based on the actual repository as of 2026-08-10.

---

## INVENTORY (read this first)

**Implemented subsystems:**
- SQLite persistence layer — 6 tables, append-only messages, full audit trail
- Provider adapter registry — self-registering, credential-gated, vendor names never leave `relay/providers/`
- Context builder — two strategies (`full_transcript`, `last_k`), token-budgeted packet assembly
- Keyed memory store — dotted-key slots, upsert/supersession, 6 item types, atomic apply
- Extraction pipeline — LLM-driven JSON extraction, key-reuse drift alarm, cadence control
- Artifact subsystem — versioned files, focus toggle, context inclusion
- Streamlit chat UI — provider dropdown, Context Inspector, "Extract now" button
- Password gate — `hmac.compare_digest`, fail-closed, server-env only
- Session turn cap — `RELAY_PUBLIC_MAX_TURNS`, checked before provider call
- Session isolation — per-session `:memory:` SQLite in public mode
- Offline benchmark — oracle-seeded context-builder evaluation, 54 question-budget evaluations
- Hard live test harness — T1–T8 across all 4 cloud providers, PASS/FAIL/RATE_LIMIT distinction
- Render deployment — Docker, `render.yaml`, secrets managed in dashboard

**Provider adapters (7 registered):**
- `gemini` — Google Generative AI, exact token counting, model: `gemini-3.5-flash-lite`
- `groq` — Groq Cloud via OpenAI-compatible SDK, model: `openai/gpt-oss-20b`
- `mistral` — Mistral AI SDK, `embed_system_in_user=True` flag, model: `mistral-small-latest`
- `openrouter` — OpenRouter via OpenAI SDK, model: `openrouter/free`
- `claude` — Anthropic SDK, exact token counting, `ANTHROPIC_API_KEY` not configured in demo
- `ollama` — local daemon via OpenAI-compatible endpoint, requires `ollama serve`
- `mock` — fully offline, keyword-lookup in context, no API key needed, used in CI

**Context strategies (2 implemented):**
- `full_transcript` — entire message history; used as control condition
- `last_k` — most recent k messages, hard-truncated to fit budget; the named baseline

**Memory model:**
- 6 item types: `DECISION`, `CONSTRAINT`, `FACT`, `PREFERENCE`, `OPEN_QUESTION`, `TASK`
- 4 statuses: `ACTIVE`, `SUPERSEDED`, `RESOLVED`, `RETRACTED`
- Keys: dotted lowercase slots, e.g. `datastore.primary`, `api.framework`
- Supersession: old row kept with `status=SUPERSEDED` and `superseded_by→new_id`

**Deployment model:**
- Local: persistent `relay.db` SQLite, all 7 adapters available
- Public hosted: Render free tier, Docker, `RELAY_PUBLIC=true`, per-session `:memory:` SQLite, password gate, 4 cloud providers only, 20-turn cap

**Evaluation assets:**
- `results/retention_heldout.json` — 3 held-out fixtures × 6 questions × 3 budgets = 54 evaluations
- `results/retention.json` — dev fixture at budget=800
- `results/retention_dev_budget_sweep.json` — dev fixture across 4 budgets
- `scripts/measure_context_retention.py` — offline benchmark runner
- `eval/hard_test.py` — live multi-provider integration harness

---

## SECTION 1 — PROJECT ONE-LINER

**Precise definition:**

> ContextRelay stores conversational and project state in a structured external database, extracts durable decisions into a keyed memory layer, and assembles a token-budgeted context packet for whichever LLM provider handles the next turn.

**What "provider-agnostic conversational continuity" actually means:**

Each LLM provider has its own API, its own context window, and its own session state. When a user switches from Gemini to Mistral mid-project, neither provider has any knowledge of what was discussed with the other. ContextRelay solves this by owning the state externally. It does not transfer neural weights, hidden states, or embeddings between providers. It reconstructs the relevant project state from its own database and sends it to the new provider as ordinary text in a structured system prompt.

**What it does NOT claim:**
- ✗ Transfer of hidden neural states between models
- ✗ Shared internal memory between model instances
- ✗ Unlimited context (budget is explicit and bounded)
- ✗ Model training or fine-tuning
- ✗ Provider-independent hidden state of any kind

---

## SECTION 2 — PROBLEM STATEMENT

**The core problem:**

A user has a long conversation with one LLM. Over 50–100 turns, important things emerge: the primary datastore is PostgreSQL, they switched from MongoDB, the API framework is FastAPI, auth uses JWT, they deploy on AWS. These facts are embedded somewhere in the transcript.

When the user switches to a different provider, or when the conversation is long enough that early turns fall outside the context window, this information is lost. The naive solution — send the whole transcript — fails for several reasons:

1. **Context-window limits.** A 100-turn conversation at ~200 tokens/turn = ~20,000 tokens. Many providers have limits or sharp cost increases beyond a window.

2. **Token cost.** Sending the full transcript on every turn is expensive. At 10¢/million tokens and 20k tokens per turn, 100 turns costs ~$0.20 for context alone.

3. **Stale decisions.** The transcript contains the decision to use MongoDB AND the later decision to switch to PostgreSQL. A model reading the full transcript might treat both as currently valid. There is no structural signal about which one is current.

4. **Superseded state.** Without explicit supersession, "we switched to PostgreSQL" is just another sentence, not a structured update to a slot.

5. **Long-range information.** A decision made in turn 2 may be referenced in turn 87. A `last_k` window that only includes turns 80–87 never sees it.

6. **Provider switching.** A new provider has zero knowledge of what happened with the old one. Without an external state layer, the user must manually re-explain every decision.

7. **Auditability.** There is no record of why decisions were made, what was rejected, or when things changed.

**The structured-state alternative:**

Instead of relying on the raw transcript, ContextRelay extracts durable facts into a keyed store. The key `datastore.primary` holds exactly one current value. When the user switches from MongoDB to PostgreSQL, the old row is marked SUPERSEDED and a new row is inserted. When the next turn is assembled, the packet contains the current state with the rejected alternative noted, not a transcript that mentions both neutrally.

---

## SECTION 3 — HIGH-LEVEL ARCHITECTURE

```
USER (types a message)
        │
        ▼
┌───────────────────┐
│   Streamlit UI    │  relay/app.py
│  (app.py)         │  - provider dropdown (built from registry)
│                   │  - strategy + budget controls
│                   │  - Context Inspector (sidebar)
└────────┬──────────┘
         │ calls
         ▼
┌───────────────────┐
│  Engine           │  relay/engine.py
│  run_turn()       │  - stores user message
│  maybe_extract()  │  - builds packet
│  last_provider()  │  - calls provider
                    │  - stores assistant reply
└───┬───────────────┘
    │
    ├──────────────────────────────────────────┐
    │                                          │
    ▼                                          ▼
┌──────────────┐                    ┌──────────────────────┐
│  SQLite DB   │  relay/db.py       │  Context Builder     │
│  6 tables:   │                    │  relay/context/      │
│  projects    │◄───────────────────│  builder.py          │
│  conversations│                   │  render.py           │
│  messages    │                    │                      │
│  memory_items│                    │  Assembles Packet:   │
│  artifacts   │                    │  - preamble          │
│  context_    │                    │  - preferences       │
│    packets   │                    │  - project name      │
└──────────────┘                    │  - coverage line     │
    │                               │  - memory items      │
    │                               │  - artifacts         │
    ▼                               │  - recent dialogue   │
┌──────────────┐                    └──────────┬───────────┘
│  Memory      │  relay/memory/                │
│  store.py    │  - upsert/supersession        │ Token-budgeted Packet
│  extract.py  │  - key-reuse drift alarm      │ (system + turns)
└──────────────┘                               │
                                               ▼
                               ┌───────────────────────────────┐
                               │        Provider Adapter        │
                               │  relay/providers/             │
                               │                               │
                               │  gemini  groq  mistral        │
                               │  openrouter  claude           │
                               │  ollama  mock                 │
                               │                               │
                               │  All implement:               │
                               │  .complete(turns, system)     │
                               │  .count_tokens(text)          │
                               │  .available()                 │
                               └────────────────┬──────────────┘
                                                │
                                                ▼
                                          LLM API response
                                                │
                                                ▼
                               stored in messages table
                               packet stored in context_packets
```

**Layer responsibilities:**

| Layer | File | Responsibility |
|-------|------|----------------|
| UI | `relay/app.py` | Render chat, sidebar controls, Context Inspector |
| Engine | `relay/engine.py` | Orchestrate one turn: store → build → call → store |
| DB | `relay/db.py` | Schema, raw SQL helpers, no ORM |
| Context builder | `relay/context/builder.py` | Assemble token-budgeted packet |
| Renderer | `relay/context/render.py` | Section ordering, text formatting |
| Memory store | `relay/memory/store.py` | Upsert/supersession, key validation |
| Extraction | `relay/memory/extract.py` | LLM → JSON → validated items |
| Providers | `relay/providers/` | Vendor-specific API calls, all quirks absorbed here |
| Models | `relay/models.py` | Plain dataclasses mirroring the 6 DB tables |

---

## SECTION 4 — COMPLETE END-TO-END TURN FLOW

**Scenario:** User types "Use PostgreSQL as our primary datastore."

### Step-by-step walkthrough

**1. Streamlit receives the message**
`app.py` receives the string from `st.chat_input(...)`. The prompt handler checks `_at_limit` (turn cap), increments `st.session_state["demo_turn_count"]` if in public mode, and detects whether the provider has changed since the last turn via `engine.last_provider(conn, conversation_id)`.

**2. Provider-switch pre-extraction (if switching)**
If the user just changed from provider A to provider B, `engine.maybe_extract(..., force=True)` runs first. This forces extraction of everything discussed with provider A before the new provider takes over. The logic: the incoming model has no other way to learn what was decided.

**3. engine.run_turn() is called**
```python
# engine.py — simplified pseudocode
def run_turn(conn, conversation_id, provider, user_text, strategy, budget, k):
    db.add_message(conn, conversation_id, "user", user_text)   # (1) persist user msg
    
    packet = builder.build(                                     # (2) build context
        conn, conversation_id,
        user_message="",   # already stored as last message
        counter=provider.count_tokens,
        strategy=strategy, budget=budget, k=k
    )
    
    reply, usage = provider.complete(                           # (3) call LLM API
        packet.turns, system=packet.system
    )
    
    db.add_message(conn, conversation_id, "assistant", reply,  # (4) persist reply
                   provider=provider.name, model=provider.model,
                   token_count=usage.completion_tokens)
    builder.save(conn, packet)                                  # (5) persist packet
    return reply, packet, usage
```

**4. Message persistence**
The user message is written to the `messages` table before the packet is built. This means the current user turn arrives inside the packet as the final dialogue turn — one code path, no possibility of double-sending.

**5. Context packet assembly (builder.build)**
The builder fetches all stored messages for the conversation. It computes budget allocations:
- context (preamble, preferences, project): 5% of budget
- artifacts: 20%
- dialogue (recent turns): 45%
- memory items: 25%
- slack: 5%

Memory items are retrieved from `store.active_items()` ordered by importance descending. Items are added one by one until the items budget is exhausted. Unused artifact or item budget cascades into the dialogue allowance.

For `last_k` strategy, the builder takes the most recent k messages and binary-halves the window until it fits. For `full_transcript`, it sends everything.

**6. Packet structure**
The builder produces two representations:
- `packet.system`: structured text containing preamble, preferences, project name, coverage line, memory items, artifacts — sent as the system prompt
- `packet.turns`: list of `{"role": "user"|"assistant", "content": "..."}` dicts — sent as the dialogue turns
- `packet.rendered_text`: `system` + dialogue together — the audit record, not the wire format

**7. Provider call**
`provider.complete(packet.turns, system=packet.system)` is called. Each adapter translates from the provider-neutral format into vendor-specific shapes. Gemini uses `parts=[{"text":...}]` and `role="model"` for assistant. Anthropic uses `system=` as a top-level parameter. Groq/OpenRouter use the OpenAI-compatible format.

**8. Usage information**
The provider returns `(reply_text, Usage(prompt_tokens, completion_tokens, exact=True/False))`. Exact=True means the provider reported real token counts; False means the adapter estimated with chars/4.

**9. Response persistence**
The assistant reply is stored in `messages` with `provider`, `model`, and `token_count` columns filled. `builder.save(conn, packet)` writes the full packet to `context_packets`.

**10. Extraction cadence**
Back in `app.py`, `engine.maybe_extract(conn, project_id, conversation_id, choice)` is called. `extract.should_extract(message_count)` returns True every 10 messages. If triggered, the extractor sends the last 14 messages (`WINDOW=14`) to the LLM and asks for a JSON array of memory items. Results are validated and upserted atomically.

**11. Streamlit rerender**
`st.rerun()` is called on success. Streamlit re-executes the entire script from the top. Messages are re-fetched from the database and rendered. This is why there are no duplicate API calls — the rerun only reads; the write already happened.

**12. Context Inspector**
The sidebar's Context Inspector reads `st.session_state["last_packet"]` (set during the turn) and the last `context_packets` row from the database. It shows: token count, budget, % used, section-level bar chart, which memory items are in the packet (`[in packet]` marker), which artifacts are included, and the full `rendered_text`.

---

## SECTION 5 — WHY MESSAGES AND MEMORY ARE DIFFERENT

**Messages** are raw, chronological, immutable dialogue. The `messages` table is append-only — nothing is ever updated or deleted. It is the complete factual record of what was said.

```
MESSAGES TABLE (examples):
role=user,      content="Let's use PostgreSQL."
role=assistant, content="Noted, PostgreSQL as primary datastore."
role=user,      content="Actually, let's switch to MongoDB."
role=assistant, content="Switched to MongoDB."
role=user,      content="Final decision: PostgreSQL."
role=assistant, content="Updated back to PostgreSQL."
```

**Memory** is structured, durable, current state. The `memory_items` table holds exactly one ACTIVE row per key slot.

```
MEMORY ITEMS after extraction:
key=datastore.primary, title="Primary datastore is PostgreSQL", status=ACTIVE
key=datastore.primary, title="Primary datastore is MongoDB",    status=SUPERSEDED → points to above
```

**Why not rely on transcript search?**

If you search the transcript for "datastore" or "PostgreSQL," you find multiple mentions. Some are current; some are superseded. Without the structured layer, you cannot answer: "which one is current right now?" The model reading a raw transcript must infer this from context and may get it wrong, especially when the switch happened many turns ago and the recent dialogue is about something else entirely.

The structured store makes the question answerable deterministically: `store.active_items()` returns exactly one row for `datastore.primary`. The extracted rejected_alternatives field explicitly marks PostgreSQL as superseded when MongoDB is current.

---

## SECTION 6 — KEYED MEMORY MODEL

### Key format
```
^[a-z0-9]+(\.[a-z0-9_]+)*$
```
Examples: `datastore.primary`, `api.framework`, `auth.strategy`, `deploy.target`, `response.style`

The pattern enforces: lowercase only, dotted segments, noun-first, most-general segment first. This naming discipline is what enables key reuse across extraction runs — if the extractor generates `db.choice` one run and `datastore.primary` the next, supersession cannot fire because the keys don't match.

**Why stable keys matter:**

Wrong:
```
database.choice.1 = PostgreSQL   ← ACTIVE
database.choice.2 = MongoDB      ← ACTIVE   (both survive!)
```

Correct:
```
datastore.primary = PostgreSQL   ← SUPERSEDED → points to MongoDB
datastore.primary = MongoDB      ← ACTIVE
```

The wrong approach leaves two contradictory rows both ACTIVE. The model sees both and picks one. The correct approach has exactly one current value.

### Item types (from `relay/models.py`)

| Type | Meaning | Example |
|------|---------|---------|
| `DECISION` | An explicit architectural or engineering choice | "Primary datastore is PostgreSQL" |
| `CONSTRAINT` | A hard requirement or restriction | "Must support concurrent writes" |
| `FACT` | A stable true statement about the project | "Project name is ArcticDB" |
| `PREFERENCE` | A stylistic or behavioral preference | "Keep responses concise, no preamble" |
| `OPEN_QUESTION` | An unresolved issue | "Which caching strategy to use?" |
| `TASK` | A current work item | "Write migration scripts" |

### Item statuses

| Status | Meaning |
|--------|---------|
| `ACTIVE` | Currently true, included in context |
| `SUPERSEDED` | Replaced by a newer value; old row retained with `superseded_by→new_id` |
| `RESOLVED` | An `OPEN_QUESTION` or `TASK` that has been answered/completed |
| `RETRACTED` | Manually removed (bad extraction); no replacement |

### Full item fields

Each `MemoryItem` has:
- `key` — the slot name
- `type` — one of the 6 types
- `title` — one-line current statement ("Primary datastore is PostgreSQL")
- `body` — reasoning, one or two sentences
- `rejected_alternatives` — what was considered and dropped ("MongoDB — schema churn")
- `status` — ACTIVE/SUPERSEDED/RESOLVED/RETRACTED
- `importance` — 1–5; drives selection order when budget is tight
- `source_message_id` — which message triggered this extraction
- `superseded_by` — FK to the replacement row (null if ACTIVE)
- `created_at`, `updated_at` — timestamps

---

## SECTION 7 — EXTRACTION PIPELINE

### Flow

```
Conversation window (last 14 messages)
      +
Active memory items (already known keys)
      │
      ▼
  build_prompt()  ─── relay/memory/extract.py
      │
      ├── system: structured JSON extraction instructions
      │           + key naming rules + item types
      │           + CONFIRMATION RULE + DECISION-CHANGE DISCIPLINE
      │
      └── user:   "Memory already recorded: [active items]"
                  "Conversation window: [transcript]"
                  "Return the JSON array."
      │
      ▼
  provider.complete(...)
      │
      ▼
  raw string response
      │
      ▼
  parse(raw)  ── strip code fences, find JSON array
      │
      ▼
  to_items(payload)  ── validate each item: type, key pattern, title, importance
      │
      ▼
  store.apply_all(...)  ── atomic upsert/supersession for all items
```

### Why extraction does not happen on every message

Each extraction call costs one LLM API call. For short messages like "thanks" or "yes, do that," there is nothing durable to extract. The current cadence: every 10 messages (`EVERY=10`), with a window of 14 messages (`WINDOW=14`). The 3-message overlap catches decisions that straddle a boundary. Re-extracting an unchanged item is a no-op (the `upsert` "unchanged" branch costs nothing).

Manual extraction via "Extract now" button exists for pre-switch consolidation and for the live demo.

### Parsing discipline

```python
def parse(raw: str) -> list[dict]:
    text = _FENCE.sub("", raw.strip()).strip()  # strip code fences
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        payload = json.loads(text[start:end+1])   # find embedded array
    if not isinstance(payload, list):
        raise ExtractionError("expected JSON array")
    if len(payload) > MAX_ITEMS:
        raise ExtractionError("runaway: too many items")
    return payload
```

Only code-fence stripping and embedded-array extraction are tolerated. The code does not attempt to repair malformed JSON. Reason: a parser that fixes bad output hides extraction quality degradation silently.

### Error handling

`maybe_extract()` in `engine.py` wraps the entire extraction in a try/except. `ExtractionError`, `ProviderError`, and `MemoryError_` are all caught and logged. The conversation continues with slightly stale memory — this is explicitly better than the conversation dying. The comment in the code: "Chat continuing with slightly stale memory is a far better outcome than the conversation dying because a model returned prose where JSON was asked for."

### The Mistral embed_system_in_user fix

`mistral-small-latest` ignores complex structured instructions when passed in the system role, returning `[]` for extraction. Diagnosis: comparing raw output with separate prompts vs. combined showed the pattern clearly.

**Solution (capability-based, not vendor-name branching):**

```python
# relay/providers/mistral_p.py
class MistralProvider:
    embed_system_in_user: bool = True   # class-level capability flag
```

```python
# relay/memory/extract.py
if getattr(provider, "embed_system_in_user", False):
    content = f"{system}\n\n{user}"
    raw, _ = provider.complete([{"role": "user", "content": content}])
else:
    raw, _ = provider.complete([{"role": "user", "content": user}], system=system)
```

Why not a vendor-name branch: the test `test_no_vendor_names_outside_the_adapter_package` greps for vendor names in all files outside `relay/providers/`. A vendor-name branch in `extract.py` would fail that test. The capability flag keeps vendor logic inside the adapter file.

Why not apply to all providers: Groq and OpenRouter hit `finish_reason=length` when system+user are combined — the verbose preamble before JSON fills the 2048-token output limit. Only providers declaring `embed_system_in_user=True` get the combined path.

---

## SECTION 8 — SUPERSESSION

### Concrete sequence

**Turn 1:** User says "Primary datastore is PostgreSQL."
After extraction:
```
memory_items:
  id=1, key=datastore.primary, title="Primary datastore is PostgreSQL",
        status=ACTIVE, superseded_by=NULL
```

**Turn 2:** User says "Switching primary datastore to MongoDB."
After extraction, `store.upsert()` fires:
```
memory_items:
  id=1, key=datastore.primary, title="Primary datastore is PostgreSQL",
        status=SUPERSEDED, superseded_by=2
  id=2, key=datastore.primary, title="Primary datastore is MongoDB",
        status=ACTIVE, superseded_by=NULL
```

**Turn 3:** User says "Actually switching to CockroachDB."
After extraction:
```
memory_items:
  id=1, key=datastore.primary, title="Primary datastore is PostgreSQL",
        status=SUPERSEDED, superseded_by=2
  id=2, key=datastore.primary, title="Primary datastore is MongoDB",
        status=SUPERSEDED, superseded_by=3
  id=3, key=datastore.primary, title="Primary datastore is CockroachDB",
        status=ACTIVE, superseded_by=NULL
```

**What the context packet shows:**
```
[ACTIVE DECISIONS]
- datastore.primary: Primary datastore is CockroachDB  [2026-08-10]
    why: Time-series requirements need distributed SQL
    rejected: MongoDB - schema churn; PostgreSQL - no horizontal scale
```

The model sees exactly one current value. The old values survive as `rejected_alternatives`, providing auditability without presenting stale state as current fact.

### Why not delete old rows

Old rows are how you answer: "What did we use before CockroachDB? Why did we reject PostgreSQL?" Auditors, debugging sessions, and demo walkthroughs all benefit from the full history. The `store.superseded_pairs()` function returns `(old, new)` pairs for display in the Context Inspector.

### The upsert logic (store.py)

```python
def upsert(conn, project_id, item, source_message_id=None):
    existing = get_active(conn, project_id, item.key)

    if existing is None:
        return "inserted", _insert(...)         # new slot

    if normalize_body(existing) == normalize_body(item):
        return "unchanged", existing.id         # idempotent re-extraction

    new_id = _insert(..., commit=False)
    db.execute("UPDATE memory_items SET status='SUPERSEDED', superseded_by=? WHERE id=?",
               (new_id, existing.id), commit=False)
    conn.commit()
    return "superseded", new_id
```

`normalize_body` collapses whitespace, casefolds, and drops trailing punctuation before comparison. This prevents a re-extraction of the same fact from creating a spurious supersession due to punctuation differences.

---

## SECTION 9 — CONTEXT BUILDER

### What enters a packet

```
packet.system =
  [PREAMBLE]      You are resuming work already in progress...
  [PREFERENCES]   project-level preferences_text (from projects table)
  [PROJECT]       project name
  [COVERAGE]      "Full transcript included (42 messages)" or
                  "Verbatim from msg 120; 38 earlier messages not included."
  [ACTIVE DECISIONS]    DECISION and FACT items, importance-ordered
  [USER PREFERENCES]    PREFERENCE items
  [CONSTRAINTS]         CONSTRAINT items
  [OPEN QUESTIONS]      OPEN_QUESTION items
  [CURRENT TASK]        TASK items
  [ARTIFACTS]           focused artifact files with path headers

packet.turns = [
  {"role": "user",      "content": "..."},
  {"role": "assistant", "content": "..."},
  ...  (recent dialogue)
]
```

The dialogue travels as native role-tagged turns, not inside the system string. This matters because providers use role structure for attention and prompt caching. Including the dialogue in both `system` and `turns` would transmit it twice, wasting tokens.

`rendered_text` (what the Context Inspector shows) includes everything for auditing — it is NOT the wire format sent to the API.

### Budget allocation

```python
SPLIT = {
    "context":   0.05,   # preamble, preferences, project name
    "artifacts": 0.20,
    "dialogue":  0.45,
    "items":     0.25,
    "slack":     0.05,
}
```

Unused artifact or item budget cascades into dialogue. This means when no artifacts are focused, the full 20% goes to recent dialogue.

### Item selection

Items are fetched by `store.active_items()`, ordered by `importance DESC, updated_at DESC`. Items are added one by one until the items budget is exhausted. This means high-importance items always fit; low-importance items may be dropped at tight budgets.

### Token counting strategy

`_fits()` uses `estimate_tokens(text)` (chars/4) for fitting decisions — this is free and runs in a loop. `_measure()` uses the provider's real `count_tokens()` for the final budget accountability, applying a 15% safety margin when the count is an estimate. The 5% slack in the budget split absorbs the estimator/reality discrepancy.

Why not use the real counter for everything: some provider counting endpoints are network round-trips. A builder that measured every candidate window with a real API call would add 6+ HTTP requests per turn.

---

## SECTION 10 — TOKEN BUDGET

### Why it exists

LLM APIs accept up to their context window limit, but sending unnecessary tokens costs money and increases latency. More importantly, sending a 50,000-token transcript when only 3,000 tokens of it are actually relevant is a waste that also dilutes the model's attention.

### The tradeoff made explicit

```
Full transcript: 10,000 tokens
Budget: 3,000 tokens

keyed_memory:
  Items (decisions, preferences): 750 tokens  (compressed state)
  Artifacts: 600 tokens
  Recent dialogue: 1350 tokens
  Total: ~2,700 tokens

last_k_only:
  Recent dialogue: 2,700 tokens  (same budget, more raw messages)
  Total: ~2,700 tokens
```

The keyed strategy trades recent dialogue tokens for compressed structured state. `datastore.primary = PostgreSQL` is ~10 tokens and represents information that might otherwise require 200 tokens of back-and-forth to reconstruct from raw transcript.

At very large budgets (70%+ of conversation size), the advantage shrinks because recent dialogue can fit everything anyway. This is visible in the benchmark results.

### `packet.over_budget`

If the final measured token count exceeds the budget, `packet.over_budget` is True and the Context Inspector shows a warning. The `last_k` strategy's binary-halving loop prevents this for that strategy; `full_transcript` can exceed budget when conversation is very long.

---

## SECTION 11 — CONTEXT STRATEGIES

### `full_transcript`
**Algorithm:** Send all stored messages as turns. No truncation.
**Purpose:** Control condition. Establishes what perfect recall looks like.
**Strength:** Maximum information. Cannot miss something that was said.
**Weakness:** Grows without bound. Very long conversations will exceed provider context windows. Expensive.
**Failure mode:** 429 or context-length errors on long conversations.

### `last_k`
**Algorithm:** Take the most recent k messages. Binary-halve the window if it exceeds the dialogue budget share. Enforce a minimum of 2 messages (MIN_K=2).
**Purpose:** Practical sliding-window baseline. Fast, cheap, deterministic.
**Strength:** Always fits the budget. Recent context is usually the most relevant.
**Weakness:** Drops everything beyond k messages. Decisions made early in a long conversation are invisible.
**Failure mode:** A decision made in turn 2 is invisible by turn k+2.

### Why only two strategies

The benchmark establishes `last_k` as the baseline that any smarter strategy must beat. Having exactly two implemented strategies makes the comparison clean: one is the oracle control (`full_transcript`), one is the practical baseline (`last_k`), and the keyed memory layer is added on top of `last_k` to form the experimental condition.

---

## SECTION 12 — BENCHMARK DESIGN

### Critical methodological point

**The offline benchmark is Pipeline B:**

```
Step 1: Pre-seed golden memory (oracle extraction — bypasses real extractor)
Step 2: Run context builder with two strategies
Step 3: Score whether expected phrases appear in rendered_text

This measures: "Given correct memory, does the context builder preserve it?"
This does NOT measure: extraction quality, model answer accuracy, end-to-end recall
```

Why oracle memory: extraction quality is LLM-dependent and non-deterministic. By seeding the memory correctly, the benchmark isolates the context construction layer. If this pipeline fails, it is a bug in the builder, not the extractor.

The benchmark script says explicitly:
> "What this measures: Given correctly pre-extracted keyed state (oracle memory), does context construction under a bounded token budget make the right information available to the model?"

### Sample structure

```
3 held-out fixtures (arch / ML / debug scenarios)
× 6 questions each
= 18 unique questions

× 3 budget conditions (30% / 50% / 70% of fixture estimated size)
= 54 question-budget evaluations
```

Important: 54 evaluations ≠ 54 independent questions. It is 18 questions each tested at 3 budget levels. Do not describe this as "we tested 54 independent questions."

### Scoring

Each question has `expected_phrases` (e.g., `["postgresql"]`) and a `category`. A hit is a case-insensitive substring match. For keyed_memory, if the relevant memory item is in the packet's `selected_item_ids`, the scorer looks in the item's structured fields (title/body for current state, rejected_alternatives for superseded history). For last_k, it searches `rendered_text` directly.

The `stale_phrase_diagnostic` checks whether the OLD superseded value appears in context without the new one. It was 0.0 across all conditions in the current results.

---

## SECTION 13 — BENCHMARK RESULTS

### Verified numbers from `results/retention_heldout.json`

**Aggregate across 3 held-out fixtures × 3 budgets = 54 evaluations:**

| Metric | keyed_memory | last_k_only |
|--------|-------------|-------------|
| overall context_recall | 36/54 = **0.67** | 27/54 = **0.50** |
| current_state_recall | 20/24 = **0.83** | 19/24 = **0.79** |
| long_range_recall | 10/24 = **0.42** | 8/24 = **0.33** |
| current_after_supersession_recall | 6/9 = **0.67** | 6/9 = **0.67** |
| superseded_history_recall | 6/6 = **1.00** | 0/6 = **0.00** |

### Correct interpretation (how to discuss this in interviews)

**Strongest finding:** superseded history recall is 1.00 vs 0.00. The keyed strategy retains all 6 superseded-value questions; last_k retains none of them. This makes intuitive sense: last_k has no memory of what was decided and then changed; it only sees recent dialogue.

**Moderate finding:** long_range recall is 0.42 vs 0.33. A 9-percentage-point advantage at a 24-sample size. Present this as "an observed difference," not a proven generalization.

**Small finding:** current_state recall is 0.83 vs 0.79. Four-percentage-point difference. At tight budgets, both strategies compete for the same dialogue window. The keyed strategy sometimes uses tokens on memory items and has fewer dialogue turns, while last_k can include more recent turns that happen to mention the current decision.

**Tied finding:** current_after_supersession recall is 0.67 for both. After a supersession event, the decision appears in both the keyed item and in the recent dialogue (since the switch was recent). Both strategies recover it.

**Budget convergence:** At 70% budget, the differences shrink. When the budget is large enough to include most of the conversation, last_k's raw transcript approach catches up to keyed memory. The structured advantage is most pronounced at tight budgets (30%).

**How to avoid overclaiming:**

Say: "The clearest observation is that the keyed strategy preserved all 6 superseded-history questions that last_k missed entirely. For current-state recall the difference was small — 0.83 vs 0.79 — and at larger budgets the approaches often converge."

Do not say: "ContextRelay beats last_k everywhere." It does not. current_after_supersession is tied, and at 70% budget the overall advantage shrinks substantially.

---

## SECTION 14 — ARTIFACT SYSTEM

### What an artifact is

An artifact is a named file associated with a project: `architecture.md`, `schema.sql`, `config.yaml`. It is versioned, focusable, and token-budgeted.

### Key behaviors

**Identity:** `(project_id, path)` is the stable identity. Multiple versions exist as separate rows with monotone version numbers. `UNIQUE(project_id, path, version)` enforces uniqueness.

**Versioning:** `db.upsert_artifact()` reads the current `MAX(version)`, defocuses all prior versions, and inserts a new row with `version+1` and `in_focus=1`. Old versions are never deleted — they are part of the audit trail.

**Focus:** Only artifacts with `in_focus=1` enter the context packet. The user can toggle focus per artifact in the sidebar. When `in_focus=0`, the artifact exists in the database but consumes no context tokens.

**Token budget:** Artifacts consume from the `artifacts` share (20% of total budget). If multiple artifacts are focused, they are added one by one until the budget is exhausted. Oversized artifacts are skipped.

**Packet metadata:** `packet.artifact_ids` records which artifact rows contributed to a packet. The Context Inspector displays `[in packet]` markers.

**Why separate from memory:** Artifacts are large, structured file content. Memory items are small, semantic facts. They have different update semantics (artifacts are versioned file replacements; memory items are superseded decision slots), different content types, and different budget shares.

---

## SECTION 15 — CONTEXT INSPECTOR

### Why it exists

The system makes invisible decisions: which memory items fit in the budget, which artifacts are included, how many turns of history are shown. Without observability, users and developers cannot understand why the model answered the way it did.

### What it shows

From `app.py`'s sidebar, when `last is not None` (a packet was built):
- **Token count** — actual tokens used (`last["token_count"]`)
- **Budget** — the configured budget limit
- **% Used** — token_count / budget as a percentage
- **Over-budget warning** — if token_count > budget
- **Strategy and build time** — `last["strategy"]` and `build_ms`
- **Section bar chart** — `_packet.section_tokens` distributed across PREAMBLE / ACTIVE DECISIONS / RECENT DIALOGUE / etc.
- **Memory in packet** — list of active items with `[in packet]` markers for items in `_packet.selected_item_ids`
- **Artifacts in packet** — list of focused artifacts with `[in packet]` markers
- **Rendered context** — `last["rendered_text"]` in a code block — the full audit representation

### Important clarification for interviews

`rendered_text` is the audit record. It contains everything — system context plus dialogue — in one readable text. It is NOT a byte-for-byte HTTP payload sent to a provider. The actual wire format separates `system` and `turns`. Gemini, Anthropic, Mistral, and OpenAI-compatible adapters each require different JSON shapes; the adapters handle this translation. The inspector shows the canonical readable form, not any specific wire format.

---

## SECTION 16 — PROVIDER ABSTRACTION

### The contract (`relay/providers/base.py`)

```python
class Provider(Protocol):
    name: str
    model: str

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]: ...
    def count_tokens(self, text: str) -> tuple[int, bool]: ...    # (count, exact)
    def limits(self) -> dict[str, int]: ...                       # context_window, max_output
    def available(self) -> bool: ...
```

`Turn = dict[str, str]` — just `{"role": "user"|"assistant", "content": "..."}`.

### All 7 registered adapters

| name | file | key env var | exact count | notes |
|------|------|-------------|-------------|-------|
| `gemini` | `google_p.py` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | ✓ | role="model" for assistant |
| `groq` | `groq_p.py` | `GROQ_API_KEY` | ✗ (estimate) | OpenAI-compatible, `GROQ_MAX_OUTPUT=2048` |
| `mistral` | `mistral_p.py` | `MISTRAL_API_KEY` | ✗ (estimate) | `embed_system_in_user=True` |
| `openrouter` | `openrouter_p.py` | `OPENROUTER_API_KEY` | ✗ (estimate) | OpenAI SDK, 50 req/day free |
| `claude` | `anthropic_p.py` | `ANTHROPIC_API_KEY` | ✓ | system as top-level param |
| `ollama` | `ollama_p.py` | none (daemon ping) | ✗ (estimate) | requires `ollama serve` |
| `mock` | `mock_p.py` | none | ✗ (estimate) | keyword lookup in context |

### Adding a provider

One new file `relay/providers/newprovider_p.py` + one import line in `relay/providers/__init__.py`. The test `test_adding_a_provider_touches_one_file_plus_one_import` verifies this claim structurally.

### Provider leakage test

`tests/test_no_provider_leakage.py` greps for vendor names (`anthropic`, `gemini`, `groq`, `mistral`, `openrouter`, `ollama`, etc.) in every file outside `relay/providers/`. If a vendor name appears in `app.py`, `engine.py`, `context/builder.py`, or `memory/extract.py`, the test fails. This mechanically enforces the abstraction.

### Why mock exists

1. CI runs without API keys — mock is always `available() = True`
2. Deterministic: answers by keyword-matching against the context it was handed
3. If the packet is wrong, the mock's answer is visibly wrong — it exercises the actual packet, not a stub
4. Exercises the `exact=False` branch of token budgeting (mock reports estimates)

---

## SECTION 17 — PROVIDER SWITCHING (The Best Interview Example)

### Setup with Provider A (Gemini)

Turn 1: "I'm building an API. Use PostgreSQL as the primary datastore."
Turn 2: "Use FastAPI as the API framework."
Turn 3: "Actually switch PostgreSQL to MongoDB."

After extraction (force before switch), the memory store contains:
```
datastore.primary  = MongoDB      [ACTIVE]  (PostgreSQL is SUPERSEDED, noted as rejected)
api.framework      = FastAPI      [ACTIVE]
```

### Switch to Provider B (Mistral)

User selects Mistral from the dropdown. Before the first Mistral turn, `maybe_extract(force=True)` runs to flush anything not yet extracted.

### Provider B answers

User asks: "What stack are we currently using, and which database did we replace?"

Provider B receives a packet containing:
```
[ACTIVE DECISIONS]
- datastore.primary: Primary datastore is MongoDB
    rejected: PostgreSQL - switched for document flexibility
- api.framework: API framework is FastAPI
```

Provider B answers: "We're using MongoDB with FastAPI. We previously used PostgreSQL."

### Why Provider B can answer

**Provider B does NOT receive Provider A's neural state.** It has never heard of this project. It answers correctly because ContextRelay:
1. Extracted the decisions from Provider A's conversation
2. Stored them as structured memory items
3. Reconstructed a context packet and sent it to Provider B as ordinary text

This is the core claim. Provider-agnostic continuity through external state management.

---

## SECTION 18 — DEPLOYMENT ARCHITECTURE

### Local mode

```
Developer machine
┌─────────────────────────────────────────────────────┐
│  .env  (GOOGLE_API_KEY, GROQ_API_KEY, ...)          │
│  relay.db  (persistent SQLite)                       │
│  streamlit run relay/app.py                          │
│                                                     │
│  Available:  gemini, groq, mistral, openrouter,     │
│              claude (if key present),               │
│              ollama (if daemon running),            │
│              mock (always)                          │
└─────────────────────────────────────────────────────┘
```

`relay.db` persists between sessions. All 7 adapters may be available depending on credentials.

### Public hosted mode (Render)

```
Internet user (browser)
        │
        ▼ HTTPS
┌──────────────────────────────────────────────────────┐
│  Render free-tier web service                        │
│  Docker image (python:3.12-slim + relay/ package)   │
│  ENV RELAY_PUBLIC=true                               │
│                                                      │
│  Password gate  ←── RELAY_DEMO_PASSWORD (server env) │
│                                                      │
│  Per-session :memory: SQLite                         │
│  (session A cannot see session B's data)             │
│                                                      │
│  Hosted allowlist: gemini, groq, mistral, openrouter│
│  (claude, ollama, mock blocked in public mode)      │
│                                                      │
│  Turn cap: RELAY_PUBLIC_MAX_TURNS=20                 │
│  API keys: in Render dashboard env vars (never in   │
│            image or source code)                    │
└──────────────────────────────────────────────────────┘
        │
        ▼  API calls
 Google / Groq / Mistral / OpenRouter
```

### render.yaml

The `render.yaml` file commits non-secret config (`RELAY_PUBLIC=true`, `RELAY_PUBLIC_MAX_TURNS=20`) and declares secret vars with `sync: false` (meaning Render reads them from the dashboard, never from the YAML file). Model selection vars are also `sync: false` to prevent deploy from overwriting dashboard-configured values.

---

## SECTION 19 — PASSWORD GATE

### Why it exists

The hosted demo can connect to real model APIs that cost money. Without any access control, automated bots could exhaust the API quota in minutes. The password is not intended as enterprise authentication — it is a simple API-quota protection layer.

### How it works

```python
# relay/auth.py
def check_password(entered: str) -> bool:
    server = os.environ.get("RELAY_DEMO_PASSWORD", "")
    if not server:
        return False           # fail-closed: no password configured → nobody enters
    return hmac.compare_digest(entered.encode(), server.encode())
```

`hmac.compare_digest` performs a constant-time comparison. This prevents timing attacks: a naive `entered == server` leaks information about how many characters match through execution time. The constant-time comparison takes the same time regardless.

**Fail-closed:** If `RELAY_DEMO_PASSWORD` is not set in the server environment, `gate_configured()` returns False and the app displays "Demo access is not configured." Nobody can enter.

**What it provides:** Prevents casual public access and bot exploitation of API quota.

**What it does NOT provide:** Per-user identity, per-user quota, production-grade authentication, rate limiting, brute-force protection.

---

## SECTION 20 — SESSION ISOLATION

### Why `:memory:` SQLite per session

In public mode, each Streamlit session gets its own in-memory SQLite connection:
```python
if "conn" not in st.session_state:
    st.session_state["conn"] = db.bootstrap(":memory:")
conn = st.session_state["conn"]
```

Session A's conn ≠ Session B's conn. They are completely separate SQLite databases. Project data, messages, and memory items from one session cannot be read by another.

### Tradeoff

**Privacy/isolation:** Each session is a clean slate. One user cannot see another's work.

**Ephemeral persistence:** If the user refreshes the browser or Streamlit restarts, the in-memory database is gone. The conversation cannot be resumed. For a recruiter demo, this is acceptable — each demo starts fresh.

**Why not a shared persistent database for public mode:** Any shared persistent store creates data isolation concerns (user A seeing user B's decisions), quota management concerns (one long-running session consuming all space), and PII concerns (conversations stored on the server).

### T8 test

`tests/test_session_isolation.py` and the hard-test T8 both verify this. Two separate `:memory:` connections are created. Session A stores "project code ALPHA-7." Session B stores "project code BETA-9." After extraction:
- Session A's recall question returns ALPHA, not BETA
- Session B's recall question returns BETA, not ALPHA

---

## SECTION 21 — PUBLIC TURN LIMIT

### Configuration

```python
# relay/limits.py
DEFAULT_MAX_TURNS = 20

def public_max_turns() -> int:
    val = int(os.environ.get("RELAY_PUBLIC_MAX_TURNS", DEFAULT_MAX_TURNS))
    return max(1, val)   # never returns 0

def is_at_limit(turn_count: int, max_turns: int) -> bool:
    return turn_count >= max_turns
```

### Why the check happens before the provider call

From `app.py`:
```python
if prompt:
    if _PUBLIC and is_at_limit(st.session_state.get("demo_turn_count", 0), public_max_turns()):
        st.session_state["_chat_error"] = "Demo session limit reached."
        st.rerun()
    ...
    # provider call happens AFTER this check
```

If the check happened after the provider call, the API would be charged for a turn that should have been blocked. The intent is quota protection, which only works if consumption is stopped before the API call.

### Streamlit reruns do not count

The turn counter is only incremented when a user submits a new message (`if prompt:`). Streamlit reruns triggered by `st.rerun()` on success or by sidebar widget changes do not increment the counter.

---

## SECTION 22 — STREAMLIT REQUEST FLOW AND THE BUG WE FIXED

### How Streamlit reruns work

Streamlit re-executes the entire `app.py` script on every interaction. There is no traditional request/response model. State persists via `st.session_state`. When `st.rerun()` is called, the script executes again from the top.

### The bug we found and fixed

**Symptom:** User sent a message. The provider responded (visible in logs and database). But the UI appeared unchanged — no new message appeared.

**Root cause:** The original code called `st.rerun()` unconditionally after the try/except block:
```python
# BROKEN
try:
    reply, packet, usage = engine.run_turn(...)
    st.session_state["last_packet"] = packet
except ProviderError as e:
    st.error(str(e))   # renders error
st.rerun()             # called immediately, wipes the error before it renders
```

On error, `st.error()` wrote to the UI. Then `st.rerun()` fired immediately, re-executing the script before the error could render. The error message was gone. On success, the rerun was needed but happened correctly. The confusion: providers were responding (DB stored the reply) but the UI wasn't showing it.

**Fix:** Store errors in session state; display on next render:
```python
# FIXED
if "_chat_error" in st.session_state:
    st.error(st.session_state.pop("_chat_error"))  # shown on render

try:
    reply, packet, usage = engine.run_turn(...)
    st.session_state["last_packet"] = packet
    st.rerun()                                     # only on SUCCESS
except ProviderError as e:
    st.session_state["_chat_error"] = str(e)       # stored for next render
    st.rerun()
except Exception as e:
    st.session_state["_chat_error"] = f"Unexpected error: {type(e).__name__}: {e}"
    st.rerun()
```

The `_chat_error` persists across the rerun and is displayed at the top of the next render. The `.pop()` removes it so it only shows once.

---

## SECTION 23 — HARD LIVE TEST SUITE (T1–T8)

### What each test does

| Test | Providers | What is tested |
|------|-----------|----------------|
| T1 | All 4 | Basic chat: does each provider reply with non-empty text and positive token count? |
| T2 | All 4 | Extraction: does each provider extract structured keys including `datastore.*`? |
| T3 | Gemini | Supersession: 3 consecutive overwrites of same key → 1 ACTIVE, 2 SUPERSEDED, final = CockroachDB |
| T4 | All 4×4=12 combos | Cross-provider matrix: context built with A, answered by B, score ≥3/5 facts |
| T5 | Gemini | Adversarial: contradictory decisions in one message → extracts something, unique key |
| T6 | 2 providers | 8 decisions via A → extract → B asked to recall ≥5 technologies |
| T7 | 3 providers | Three-way chain: A builds context, B adds context, C recalls from both |
| T8 | Gemini | Session isolation: ALPHA session knows ALPHA, no BETA bleed; BETA session knows BETA, no ALPHA bleed |

### Latest verified results

| Test | Status |
|------|--------|
| T1 | ✓ 8 PASS — all 4 providers reply |
| T2 | ✓ 8 PASS — all 4 providers extract keys |
| T3 | ✓ 3 PASS — supersession chain works |
| T4 | ✓ 10 PASS, 2 RATE_LIMIT (groq→openrouter, mistral→openrouter: OpenRouter free tier daily limit) |
| T5 | ✓ 2 PASS |
| T6 | ✓ 2 PASS (run with gemini+mistral after groq/openrouter quota exhausted) |
| T7 | ○ 1 SKIP_PROVIDER (groq+openrouter both at daily cap; three-provider chain requires 3 distinct providers) |
| T8 | ✓ 4 PASS |

### Status distinction

| Status | Meaning |
|--------|---------|
| PASS | Logical assertion satisfied |
| FAIL | Logical assertion violated — code bug |
| RATE_LIMIT | Provider returned 429 or quota exhausted — infrastructure, not code |
| SKIP_PROVIDER | Not enough providers available (no credentials or all at quota) |
| ERROR | Unexpected exception unrelated to provider infrastructure |

RATE_LIMIT and SKIP_PROVIDER do NOT indicate logical failures. T7 is SKIP_PROVIDER because both groq and openrouter exhausted their free daily quotas during the same session, leaving only 2 providers, and T7 requires 3 distinct ones. The three-provider chain logic was verified in prior runs.

---

## SECTION 24 — DATABASE / STORAGE DESIGN

### Schema (6 tables, `relay/db.py`)

| Table | Purpose | Key columns | Notes |
|-------|---------|-------------|-------|
| `projects` | Top-level container | `id`, `name`, `preferences_text` | One default project created on first use |
| `conversations` | Dialogue sessions within a project | `id`, `project_id` FK, `title` | Multiple conversations per project possible |
| `messages` | Every turn ever sent | `id`, `conversation_id`, `role`, `content`, `provider`, `model`, `token_count` | **Append-only. Never updated.** |
| `memory_items` | Keyed structured memory | `id`, `project_id`, `type`, `key`, `title`, `body`, `rejected_alternatives`, `status`, `importance`, `source_message_id`, `superseded_by` | Index on `(project_id, key, status)` |
| `artifacts` | Named versioned files | `id`, `project_id`, `path`, `version`, `content`, `content_hash`, `in_focus` | `UNIQUE(project_id, path, version)` |
| `context_packets` | One row per turn | `id`, `conversation_id`, `strategy`, `budget`, `rendered_text`, `token_count`, `section_tokens_json`, `selected_item_ids_json`, `artifact_ids_json`, `build_ms` | Audit trail |

### Important invariants enforced by schema

- `messages`: no UPDATE or DELETE ever runs on this table (audit integrity)
- `memory_items`: `(project_id, key, status=ACTIVE)` should hold at most one row — enforced by the upsert logic (not a DB constraint, but tested)
- `artifacts`: `UNIQUE(project_id, path, version)` prevents duplicate versions
- Foreign keys ON with `PRAGMA foreign_keys = ON`

### Migration

`init_db()` runs `CREATE TABLE IF NOT EXISTS` for all tables. An ALTER TABLE adds `artifact_ids_json` to `context_packets` for existing databases that predate that column. The try/except around it silently passes if the column already exists.

---

## SECTION 25 — IMPORTANT INVARIANTS

| Invariant | Enforcement |
|-----------|-------------|
| User message stored exactly once | `db.add_message()` called once in `run_turn()` before `builder.build()` — user turn arrives as last stored message |
| Assistant response stored exactly once | `db.add_message()` called once in `run_turn()` after provider returns |
| One ACTIVE row per key | `store.upsert()` marks existing ACTIVE row as SUPERSEDED before inserting new one; `test_one_active_row_per_key` tests this |
| Superseded history retained | `status=SUPERSEDED` rows never deleted; `superseded_by` FK points to replacement |
| Atomic extraction apply | `store.apply_all()` uses `commit=False` on each individual write; one `conn.commit()` at end; `conn.rollback()` on exception |
| Public sessions isolated | `:memory:` SQLite per Streamlit session; sessions cannot share a connection |
| Blocked provider cannot be invoked | `providers.assert_hosted_allowed(choice)` called before `engine.run_turn()` in public mode |
| Token budget respected | `last_k` strategy binary-halves window until it fits; `packet.over_budget` flag set when exceeded |
| Vendor names outside providers/ raise CI failure | `test_no_vendor_names_outside_the_adapter_package` |

---

## SECTION 26 — DESIGN DECISIONS AND TRADEOFFS

| Decision | Why chosen | Alternative | Tradeoff |
|----------|-----------|-------------|----------|
| SQLite | Zero infrastructure, stdlib, works locally and in :memory: mode | PostgreSQL, DynamoDB | Not horizontally scalable; fine for current scope |
| Keyed memory over vector-only | Explicit semantic identity; supersession requires knowing "which slot" | Pure vector similarity search | Vector search returns similar items; can't distinguish current from superseded |
| Extraction every 10 messages | Balance API cost vs. freshness | Every message, or never | Every message = 2× API cost per turn; never = stale memory accumulates |
| Manual "Extract now" | User control for demo walkthroughs | Fully automatic | Demo clarity; user sees what extraction does |
| `last_k` as baseline | Simple, commonly used, gives keyed memory something to beat | TF-IDF retrieval, BM25 | Clean comparison; last_k is the standard "sliding window" approach |
| Streamlit for prototype | Fast UI iteration, built-in chat components | Flask + React | Not suitable for production scale; fine for prototype |
| `:memory:` SQLite for public sessions | Simple isolation, zero cleanup, no PII stored | Shared DB with user ID | Ephemeral — session restart loses data |
| Password gate vs. full auth | Sufficient for API quota protection, no user management overhead | OAuth, API keys | No identity; shared password; not production-grade |
| Server-side API keys | Keys never exposed to user; admin-controlled | User brings own key | Admin bears cost; reduces friction for demo |
| Mock provider | Always available, answers from context, drives CI | Skip live tests | Deterministic correctness test without API calls |
| Token budget with cascade | Unused artifact/item budget goes to dialogue | Fixed allocations | Responsive to actual content; avoids wasting budget |
| Supersession over deletion | Audit trail preserved; rejected alternatives carry context | Overwrite in place | More storage; much better debuggability and auditability |

---

## SECTION 27 — WHY NOT VECTOR DATABASE / RAG?

This question will come up. The honest answer is that vector retrieval solves a different problem.

**What vector retrieval does well:** Given a query, find semantically similar documents. Excellent for "which docs are relevant to this question?" over large unstructured corpora.

**What ContextRelay needs:** Know which value is CURRENT for a given semantic slot.

Consider `datastore.primary` with history:
```
PostgreSQL  [turn 5]   ← SUPERSEDED
MongoDB     [turn 20]  ← SUPERSEDED
CockroachDB [turn 35]  ← ACTIVE
```

A vector search for "what database are we using?" might return all three with similar scores — they are all semantically similar. There is no signal in the embedding that CockroachDB is current and the others are not.

ContextRelay's structured layer makes "current" explicit: one ACTIVE row per key. The status field is a first-class concept in the schema, not something that needs to be inferred from embeddings.

**When embeddings would complement this system:** For large unstructured artifacts (a 5,000-word architecture document), semantic search over the artifact content could replace the current "include full file or nothing" approach. This is a potential future extension, not a replacement for the keyed memory layer.

**How to handle the "why not RAG" question in an interview:**

> "RAG is great for document retrieval over large corpora. ContextRelay's primary problem is different: it needs to represent that a decision changed and that only the most recent value is current. A vector store can find mentions of PostgreSQL and MongoDB, but it can't tell you which one is active today without additional metadata — which is exactly what the keyed status layer provides."

---

## SECTION 28 — WHY NOT JUST SEND THE WHOLE CHAT?

**When this is a reasonable answer:**
- Short conversations (< 20 turns) with a large context budget
- No provider switching required
- Cost and latency are not concerns
- No supersession has occurred

The benchmark confirms this: at 70% budget, `full_transcript` and `last_k` approaches converge because recent history fits. For short conversations, the structured layer provides minimal benefit.

**When it fails:**
- 100-turn conversations: 20,000+ tokens per turn, expensive and slow
- Provider switches: the new provider has no knowledge of the old conversation
- Context window limits: early turns fall off the window
- Stale decisions: both "use PostgreSQL" and "switch to MongoDB" are present neutrally; the model must infer currency from context
- Long-range decisions: a choice made in turn 2 may be invisible by turn 82

The structured layer becomes more valuable as conversations grow longer, as decisions change over time, and as providers switch.

---

## SECTION 29 — WHY NOT JUST SUMMARIZE THE CONVERSATION?

**A rolling summary might say:**
> "We discussed using PostgreSQL initially, then switched to MongoDB, and later considered CockroachDB."

**The keyed store says:**
```
datastore.primary = CockroachDB   [ACTIVE]
  rejected: MongoDB, PostgreSQL
```

**Why the structured form is better:**

1. **Precision:** The summary doesn't tell you what the current value is without further parsing. The keyed store does: `active_items()` returns exactly CockroachDB.

2. **Updateability:** If the user now says "switch back to PostgreSQL," the keyed store upserts a new row and supersedes CockroachDB. A rolling summary would need to be regenerated or appended to, and the previous summary's content might contradict the new state.

3. **Provenance:** Each item has `source_message_id`, `created_at`, `updated_at`. You can trace exactly which message triggered each change. A summary has no provenance.

4. **Querying:** `store.active_items(conn, project_id, types=("DECISION",))` retrieves all decisions in one query. A summary requires NLP parsing to extract individual facts.

5. **Supersession history:** The store explicitly records what was replaced and why. A summary may or may not preserve rejected alternatives.

---

## SECTION 30 — COMPLEXITY AND PERFORMANCE

### Computational complexity (no model calls)

| Operation | Complexity | Notes |
|-----------|------------|-------|
| `db.get_messages(conn, cid)` | O(n) | n = message count; indexed by conversation_id |
| `store.active_items(conn, pid)` | O(m) | m = active memory items; indexed by (project_id, key, status) |
| `db.get_focused_artifacts(conn, pid)` | O(a) | a = focused artifacts; small in practice |
| `builder.build()` — item fitting | O(m × k) | k = budget checks per item; each check is O(len(text)/4) |
| `builder.build()` — last_k fitting | O(log(k)) | binary halving; constant number of iterations |
| `store.upsert()` | O(1) | index lookup + insert/update |
| `store.apply_all()` | O(m) | m = items in one extraction; atomic |
| `extract.parse()` | O(len(raw)) | JSON parsing |

### Dominant latency

All of the above completes in milliseconds. The dominant cost is the network roundtrip to the LLM API:
- Single turn: typically 1–5 seconds depending on provider and response length
- Extraction (when triggered): one additional API call, similar latency
- Provider-switch extraction: forced extraction adds one API call before the new turn

### Token counting

Gemini and Anthropic have exact counting endpoints (network roundtrip). Other adapters use chars/4 (free). The builder calls `_measure()` once on the final assembled packet, not once per section. Section-level attribution is computed by character-share decomposition (free) for the inspector display only.

---

## SECTION 31 — FAILURE MODES

| Scenario | Current behavior | Mitigation |
|----------|-----------------|------------|
| Provider timeout | `ProviderError` raised; stored in `_chat_error`; shown on next render | User retries |
| 429 rate limit | `ProviderError` → `_chat_error`; hard test records `RATE_LIMIT` | User waits; free tier quotas reset daily |
| Malformed extraction JSON | `ExtractionError` → logged, swallowed; conversation continues with stale memory | Automatic retry on next extraction cycle |
| Wrong semantic key (key drift) | `key_reuse_rate < 0.8` → warning logged; two contradictory rows may both be ACTIVE | Key list in Context Inspector; drift alarm |
| Context budget too small | `packet.over_budget = True`; warning in inspector | Increase budget; use last_k to fit |
| Provider unavailable (no credentials) | `available() = False`; greyed out in dropdown | Configure credentials |
| Session restart (public mode) | `:memory:` DB lost; conversation history gone | Expected behavior; not fixable without persistent storage |
| Extractor misses a decision | Decision never enters memory store | Manual "Extract now" button; longer extraction window |
| Contradictory instruction | Extractor decides based on context; most recent statement usually wins | `normalize_body` idempotency prevents spurious supersession |
| Artifact too large | Artifact skipped if it doesn't fit in artifact budget share | Reduce artifact size; increase budget |

---

## SECTION 32 — SECURITY MODEL

### What is implemented

| Control | Implementation |
|---------|---------------|
| Server-side API keys | Keys in Render env vars; never in image or source code; never sent to client |
| Password gate | `hmac.compare_digest`; fail-closed if `RELAY_DEMO_PASSWORD` not set |
| Hosted provider allowlist | `_HOSTED_ALLOWED = frozenset({"gemini","groq","mistral","openrouter"})`; `assert_hosted_allowed()` called before `run_turn()` |
| Session isolation | `:memory:` SQLite per session; no shared persistent store |
| Turn cap | `RELAY_PUBLIC_MAX_TURNS=20`; checked before provider call |

### What is NOT implemented

- No per-user identity or per-user quota
- Shared password (everyone uses the same demo password)
- No Redis-backed global rate limiter
- No brute-force protection on the password form
- No production-grade OAuth or API key management
- No input sanitization beyond what Streamlit provides

### Correct framing

> "This is a controlled demo secured well enough to prevent casual bot exploitation and anonymous API quota consumption. It is not production SaaS security. For a production deployment, I would add real authentication (OAuth or API keys per user), per-user rate limiting, and a persistent multi-user database."

---

## SECTION 33 — TESTING STRATEGY

### Layers

| Layer | Tools | What it proves | What it does NOT prove |
|-------|-------|---------------|----------------------|
| Unit: schema | pytest + in-memory SQLite | Schema constraints, roundtrip serialization | Real-world usage patterns |
| Unit: store | pytest | Upsert, supersession, key validation logic | Extraction accuracy |
| Unit: builder | pytest | Packet assembly, budget math, section ordering | Model answer quality |
| Unit: render | pytest | Section ordering, rendered text format | Model comprehension |
| Unit: auth/limits | pytest | Password comparison, turn cap logic | |
| Golden fixtures | pytest | Extraction produces specific expected keys | Different conversations |
| Offline benchmark | `scripts/measure_context_retention.py` | Context builder preserves oracle memory | Extraction quality, model answers |
| Adapter conformance | pytest (SDK types) | Vendor SDK shapes are handled correctly | Live API availability |
| Provider leakage | pytest | No vendor names outside `relay/providers/` | |
| Live provider tests | `RELAY_LIVE_TESTS=1 pytest` | Credentials work, API responds | Logic correctness (covered offline) |
| Hard live tests | `eval/hard_test.py` | Full end-to-end: chat, extract, supersede, cross-provider switch, isolation | Edge cases, adversarial inputs |
| Docker verification | Docker build + health check | Image builds, app starts | Feature correctness |

### Current pytest status

```
1336 passed, 102 skipped, 0 failed
```

**Why 102 skipped:** Live-provider tests (`RELAY_LIVE_TESTS=1` gate), tests requiring credentials not present in the environment, and quota-sensitive tests.

**Skipped ≠ Passed.** Skipped tests are not executed. They do not contribute to correctness evidence.

---

## SECTION 34 — WHAT IS NOVEL / INTERESTING

Honest framing for placement interviews:

### Engineering contributions

1. **External provider-independent state ownership.** Conversational state is stored in a structured database that no single provider owns. This is an architectural pattern, not a research contribution, but it is an unusual approach to multi-provider LLM applications.

2. **Semantic keyed decisions with supersession.** The combination of a stable key namespace, explicit current/superseded status, and atomic upsert semantics is a deliberate design choice that makes provider switching mechanically possible.

3. **Token-budgeted packet assembly with cascading.** The builder respects a hard token budget across multiple content types with cascade semantics (unused artifact budget goes to dialogue). This is practical engineering for real-world context-window constraints.

4. **Empirical comparison against last_k.** Rather than asserting the keyed approach is better, the benchmark measures it and reports the actual numbers, including where it does NOT improve (current-after-supersession recall, 70% budget conditions).

5. **Real multi-provider interoperability.** The system was tested live across 12 cross-provider combinations (Gemini, Groq, Mistral, OpenRouter), not just claimed.

6. **Provider abstraction with mechanical enforcement.** `test_no_vendor_names_outside_the_adapter_package` mechanically enforces that vendor logic stays in adapters. This is a testable architectural invariant, not just a convention.

7. **Session-safe hosted demonstration.** The public demo addresses real deployment concerns: quota protection, session isolation, server-side API keys, per-session ephemeral state.

### Language to use

- "engineering contribution" or "system design choice" — for architecture decisions
- "experimental observation" — for benchmark results
- "measured difference" or "observed in this experiment" — for numbers
- NOT "novel state-of-the-art method" or "significant improvement" without hedging

---

## SECTION 35 — WHAT DID NOT WORK / NEGATIVE RESULTS

✅ This section is mandatory. Interviewers respect honest negative results more than overclaiming.

1. **Keyed strategy does not dominate last_k everywhere.** current_after_supersession recall is tied at 0.67. At 70% budget, overall recall is similar for both strategies. The benchmark shows conditions where last_k is comparable.

2. **Current-state improvement is small.** 0.83 vs 0.79. A 4-percentage-point difference at 24 data points. This is not strong evidence of systematic improvement.

3. **Long-range recall improvement is moderate.** 0.42 vs 0.33. Nine-percentage-point difference at 24 data points. Meaningful but not large.

4. **Extraction is LLM-dependent.** The benchmark uses oracle memory, which bypasses the real extractor. Actual extraction quality varies by provider, model size, and conversation complexity. Mistral-small-latest failed to extract correctly until the `embed_system_in_user` workaround was applied.

5. **Public demo initially used mock provider.** Early versions of the demo ran with the mock adapter. The mock provides deterministic keyword lookup, not real LLM understanding. It does not demonstrate the actual value proposition to a recruiter.

6. **Provider free-tier quotas constrained live evaluation.** OpenRouter's 50 req/day and Groq's 200k TPD limits meant that the full T1–T8 suite could not be run in a single session without hitting rate limits. This is a real constraint on how often the live harness can be run.

7. **No extraction quality benchmark yet.** The current benchmark tests context construction with oracle memory. A benchmark that measures extraction accuracy (did the LLM extract the right keys from the real conversation?) does not exist.

8. **Single-instance deployment.** The current architecture is one Streamlit instance. No horizontal scaling, no background extraction queue, no async processing.

---

## SECTION 36 — FUTURE WORK

### A. Immediate engineering improvements 🔮 FUTURE WORK

- **Streaming responses** — Real-time token streaming from providers; currently waits for full response
- **Smarter extraction triggers** — Trigger extraction when a decision is explicitly stated, not just every N messages
- **Extraction confidence** — Tag low-confidence extractions for human review
- **Artifact semantic retrieval** — Embed large artifacts; retrieve relevant sections rather than including full content
- **Provider health and fallback** — Automatic retry with secondary provider on 429 or timeout

### B. Productionization 🔮 FUTURE WORK

- **Real authentication** — OAuth per user, API keys, proper session management
- **Durable multi-user storage** — PostgreSQL or similar; per-user projects and conversations
- **Global rate limiting** — Redis-backed per-user or per-IP rate limiter
- **Background extraction queue** — Celery or similar; extraction runs async, not blocking the turn
- **Observability** — Structured logging, metrics (extraction success rate, key reuse rate), tracing

### C. Research/experimental extensions 🔮 FUTURE WORK

- **Human conversation benchmarks** — Current fixtures are synthetic; real conversations have messier decision patterns
- **Extraction benchmark** — Measure extraction accuracy separately from context construction
- **Multi-model extraction** — Use a stronger model for extraction, cheaper model for chat
- **Conflict resolution** — When two extractions produce contradictory keys, flag for human resolution
- **Embeddings for large artifacts** — Vector search within artifact content

### Top 3 for interview mentions

When asked "what would you build next?" — pick these three:

1. **Streaming responses** — Most user-visible improvement; straightforward engineering
2. **Background extraction** — Remove extraction latency from the user-facing turn; needs a queue
3. **Real authentication + persistent multi-user storage** — Transforms demo into a real product

---

## SECTION 37 — HOW I WOULD PRODUCTIONIZE IT

> "If this prototype had 100k users, what would you change?"

**Current:** Streamlit single-instance + `:memory:` SQLite per session + server-side API keys

**Target architecture:**

```
Users (browser)
      │
      ▼
API/backend service  (FastAPI or similar)
 - REST endpoints: POST /turn, POST /extract, GET /memory, GET /packet
 - No Streamlit in critical path
 - Stateless replicas, horizontal scale
      │
      ├────────── Relational DB  (PostgreSQL)
      │           - Replaces SQLite
      │           - Per-user projects and conversations
      │           - Connection pooling (pgBouncer)
      │
      ├────────── Task queue  (Celery + Redis)
      │           - Background extraction after every N messages
      │           - Retry on extraction failure
      │
      ├────────── Rate limiter  (Redis)
      │           - Per-user API call quota
      │           - Per-user turn cap
      │
      ├────────── Auth service  (OAuth + JWT)
      │           - User identity
      │           - Per-user API key management
      │
      └────────── Observability  (Prometheus + Grafana)
                  - Extraction success rate
                  - Key reuse rate alarm
                  - Provider latency and error rates

Frontend: React or similar (not Streamlit)
```

Important caveat: **this does not currently exist.** Present it as hypothetical evolution.

---

## SECTION 38 — SYSTEM DESIGN INTERVIEW WHITEBOARD SEQUENCE

### 5-minute whiteboard order

1. **Problem** (30 sec): "User switches LLM providers. How does the new provider know what was decided in the old conversation?"

2. **External state store** (60 sec): Draw a box for ContextRelay between the user and the LLM APIs. Show the SQLite database with messages + memory_items tables.

3. **Memory extraction** (60 sec): Arrow from conversation to extraction call to memory store. "Every 10 messages, we call the LLM and ask it to extract structured key-value decisions from the conversation."

4. **Context packet** (60 sec): Arrow from memory store + recent dialogue → context builder → bounded packet → LLM. Show the budget split.

5. **Provider switch** (60 sec): Show Provider A building up context, extraction forced before switch, packet rebuilt and sent to Provider B. "Provider B sees reconstructed context as ordinary text."

6. **Observability** (30 sec): Context Inspector showing token usage, which memory items are in the packet, and the full rendered audit text.

### Likely follow-up questions

- "What if extraction is wrong?" → Conversation continues with stale memory; user can manually trigger re-extraction; bad extractions are logged and swallowed.
- "How do you know what's current?" → One ACTIVE row per key; supersession marks old rows.
- "How does it scale?" → It currently doesn't horizontally; here's what I'd change...
- "Why SQLite?" → Simplicity for prototype; PostgreSQL for production.
- "What does 0.67 recall mean?" → Given oracle memory, context builder preserved 67% of relevant facts in a bounded budget. Not a live model accuracy number.

---

## SECTION 39 — INTERVIEW PITCH FORMATS

### 30-second pitch

> "ContextRelay stores your project's important decisions and preferences in a structured database outside any single LLM. When you switch from one AI provider to another, it rebuilds the relevant context from that database and sends it to the new provider. The new model sees a structured summary of what was decided, not a raw transcript, so it can continue where the previous model left off. I measured that this approach retains superseded decision history perfectly, where a sliding-window approach retains none of it."

### 2-minute explanation

> "The problem I was solving: if you use one LLM for a long project conversation — choosing a database, picking a framework, making architectural decisions — and then switch to a different provider, the new one knows nothing about what was discussed.
>
> The naive fix is sending the whole transcript. But that's expensive, hits context limits, and doesn't handle the case where a decision was made in turn 3 and then changed in turn 47 — the model sees both statements without knowing which is current.
>
> ContextRelay maintains a structured memory layer. Every 10 messages, it calls the LLM and asks for a JSON array of durable decisions: 'primary datastore is PostgreSQL,' 'API framework is FastAPI.' These are stored as key-value pairs with semantic keys like `datastore.primary`. When a decision changes, the old row is marked superseded and a new row is inserted — the slot only ever has one active value.
>
> When you switch providers, it assembles a context packet from the memory store plus recent dialogue, within a token budget, and sends that to the new provider as an ordinary system prompt. The new model answers correctly because it receives the structured state, not a transcript it has to parse.
>
> I measured this with an offline benchmark — 18 unique questions across 3 held-out conversation scenarios at 3 budget levels. The keyed approach retained all superseded decision history (6/6 = 100%) while a sliding-window baseline retained none (0/6). For current-state recall the difference was smaller: 83% vs 79%.
>
> It's deployed on Render as a public demo with Gemini, Groq, Mistral, and OpenRouter."

### 5-minute deeper explanation

> **Architecture (1 min):** Describe the 6-table SQLite schema, the engine's run_turn function, the builder's budget allocation, and the provider registry.
>
> **Key example (1 min):** Walk through the provider-switch example: start with Gemini, establish PostgreSQL → MongoDB supersession, force extraction before switch, Mistral answers with MongoDB as current.
>
> **The keyed memory insight (1 min):** Explain why dotted-lowercase keys matter for supersession. Wrong: `database.choice.1` and `database.choice.2` both ACTIVE. Correct: `datastore.primary` has exactly one ACTIVE value.
>
> **Benchmark (1 min):** Explain what the benchmark actually measures (context builder with oracle memory, NOT extraction accuracy or model answer accuracy). Give the numbers. Explain where it doesn't improve: current-after-supersession tied, convergence at 70% budget.
>
> **Deployment (30 sec):** Docker on Render, per-session SQLite, password gate, 20-turn cap.
>
> **What I'd build next (30 sec):** Background extraction queue, real auth, streaming.

### 15-minute technical walkthrough order

| Topic | What to explain | Key sentence | Likely follow-up |
|-------|----------------|-------------|-----------------|
| Problem | Show long conversation, provider switch, knowledge loss | "The new provider has zero knowledge of what was decided with the old one." | Why not send the whole transcript? |
| DB schema | 6 tables, messages append-only | "Messages are immutable; memory_items are structured and current." | Why SQLite? |
| run_turn() | 13-line function, show the 5 steps | "User message stored before packet is built — one code path, no duplication." | What is a packet? |
| Context builder | Budget split, item selection, cascade | "Unused artifact budget cascades into dialogue." | How is token count measured? |
| Keyed memory | KEY_PATTERN, types, supersession | "One ACTIVE row per slot; old values retained with superseded_by pointer." | What if extraction gets the key wrong? |
| Extraction pipeline | build_prompt(), embed_system_in_user, apply_all atomically | "Malformed JSON is rejected, not repaired — to preserve signal." | How often does extraction fail? |
| Provider abstraction | Protocol, 7 adapters, leakage test | "Vendor names never appear outside relay/providers/." | How hard is it to add a provider? |
| Benchmark | Pipeline B, oracle memory, 54 evaluations, numbers | "0.67 vs 0.50 overall; 1.00 vs 0.00 for superseded history." | What does this prove? |
| Deployment | Docker, Render, public mode, password gate | "Each session gets its own in-memory SQLite — complete isolation." | How would you scale this? |
| Bugs debugged | Streamlit rerun swallowing errors; embed_system_in_user | "st.rerun() fired before st.error() could render." | What would you add next? |

---

## SECTION 40 — DEMO SCRIPT

### ~90-second recruiter demo flow

**Step 1: Unlock**
Navigate to the hosted demo URL. Enter the demo password. Click "Unlock Demo."
*Say:* "This requires a password because it connects to real LLM APIs — I didn't want bots burning through the quota."

**Step 2: Choose Provider A**
In the sidebar, select "gemini."
*Say:* "I'll start with Gemini to establish some project decisions."

**Step 3: Create decisions**
Send: "We're building a task management API. Primary database is PostgreSQL. API framework is FastAPI."
*Say:* "I'm establishing two decisions: the database and the framework."

**Step 4: Change a decision**
Send: "Actually, switch the database from PostgreSQL to MongoDB — we need document flexibility."
*Say:* "Now I'm changing a decision. ContextRelay needs to track both the old and new value."

**Step 5: Extract**
Click "Extract now" in the sidebar.
*Say:* "This forces extraction — normally it happens every 10 messages. Watch what appears under Memory."

**Step 6: Inspect supersession**
In the sidebar, open "Superseded" expander.
*Say:* "You can see PostgreSQL marked as superseded, pointing to MongoDB. The history is preserved, not deleted."

**Step 7: Switch to Provider B**
In the sidebar, change provider to "mistral."
*Say:* "Now I'm switching to Mistral. Mistral has never heard of this project."

**Step 8: Ask recall question**
Send: "What database are we using, and what did we replace it with?"
*Say:* "Mistral answers correctly. Not because it remembers — it doesn't. Because ContextRelay rebuilt the context from the memory store and sent it as text."

**Step 9: Open Context Inspector**
In the sidebar, open "Context Inspector."
*Say:* "This shows exactly what Mistral received. You can see the ACTIVE DECISIONS section, the token count, and which memory items were included in the packet."

---

## SECTION 41 — INTERVIEW QUESTIONS AND ANSWERS

### Architecture

**Q: Why did you build an external state layer instead of using the LLM's built-in memory?**

Short: Most providers offer no built-in cross-session or cross-provider memory. Even providers with memory features lock it to their own platform — switch providers and it's gone.

Deep: The goal was explicitly provider-agnostic continuity. Any solution that depends on one provider's memory API creates vendor lock-in, which defeats the purpose. External state ownership gives full control over what is stored, how long it is kept, and which providers can read it.

Trap: Don't claim "LLMs have no memory." Some do. The point is that their memory is provider-specific.

---

**Q: Why SQLite and not PostgreSQL?**

Short: SQLite is zero-infrastructure, works as `:memory:` for session isolation, and handles the single-instance load fine. PostgreSQL is the production upgrade path.

Deep: For a prototype that needs to run locally, in CI without external services, and in a Render free tier with no managed database, SQLite is the right choice. The `db.bootstrap(":memory:")` path for public sessions requires an in-process database — SQLite's `:memory:` mode is uniquely suited for this.

Trap: Don't say "SQLite doesn't scale." It does scale fine for this use case. The right answer is "it's appropriate now; PostgreSQL when you need multi-instance or multi-user."

---

**Q: How does the provider registry work?**

Short: Each adapter file uses a `@register` class decorator that adds the adapter to a global `REGISTRY` dict. The UI calls `providers.registered()` and `providers.available()` to build the dropdown.

Deep: Import-time registration via the `@register` decorator. The `__init__.py` imports each adapter module for side effects. Adding a provider is one new file + one import line. The test `test_adding_a_provider_touches_one_file_plus_one_import` verifies this structurally.

---

### Memory

**Q: What happens if the extractor produces a different key name for the same concept?**

Short: Supersession cannot fire. Two contradictory rows both stay ACTIVE. The key reuse rate metric will drop below 0.8 and trigger a warning.

Deep: This is "key drift" — the alarm the system has no other way to detect. The `key_reuse_rate` is computed and logged on every extraction run. In the Context Inspector, the "Key list (drift check)" expander shows all keys ever used with their statuses. Two similar-looking keys side by side (like `datastore.primary` and `database.choice`) is the visible signal.

Trap: Don't say "the system handles this automatically." It does NOT. Detection is the current capability; correction requires either better extraction prompts or manual retraction.

---

**Q: How do you know MongoDB is current and PostgreSQL isn't?**

Short: `status=ACTIVE` vs `status=SUPERSEDED` in the `memory_items` table. Only one row per key can be ACTIVE.

Deep: When the upsert detects a different value for an existing key, it inserts the new row first (ACTIVE), then marks the old row SUPERSEDED with `superseded_by = new_id`. The query `WHERE key = ? AND status = 'ACTIVE'` returns exactly one row. The foreign key pointer means you can also walk the history: old.superseded_by → new row.

---

### Databases

**Q: Why not use a vector database?**

Short: Vector search finds similar items; it cannot distinguish which value is CURRENT.

Deep: See Section 27. The core requirement is "what is the current value of this decision?" Vector similarity returns all mentions of the concept with similar scores. The status field (`ACTIVE`/`SUPERSEDED`) is a first-class semantic concept that needs explicit representation.

Trap: Don't trash vector databases. They excel at document retrieval. The problem is that ContextRelay needs something different.

---

**Q: Why not Redis for the session store?**

Short: The state is relational (projects → conversations → messages → memory_items → artifacts). Redis's key-value model would lose the relational structure and query capabilities.

Deep: Querying "give me all active memory items for project 3, ordered by importance" is a SQL query. In Redis, you'd need multiple keys and client-side joins. SQLite's `:memory:` mode provides the relational model with zero infrastructure.

---

### LLMs

**Q: What happens if extraction is wrong?**

Short: The conversation continues with stale or incorrect memory. The false extraction persists until overwritten by a correct one or manually retracted.

Deep: `maybe_extract()` swallows `ExtractionError`, `ProviderError`, and `MemoryError_`. Chat continuing with stale memory is explicitly better than the conversation dying. For wrong keys: if the wrong key is different from the right key, supersession won't fire and both rows may coexist. The key-drift alarm would flag this. The `store.retract()` function exists as a manual escape hatch.

Trap: Don't say "extraction is reliable." It depends on the LLM. Mistral-small-latest initially returned empty arrays until the `embed_system_in_user` workaround was applied.

---

**Q: What if two providers extract different keys for the same concept?**

Short: If the keys are different strings, supersession won't link them. Both slots would exist independently. The key-reuse rate metric would fall.

Deep: The extraction prompt explicitly shows the current active keys and instructs the model to reuse them verbatim. This is the primary defense. When Provider A extracts `datastore.primary = PostgreSQL` and Provider B is asked to extract the same conversation, it sees `datastore.primary` in the active items list and should reuse it. In practice this works well (T6/T7 tests pass), but key drift remains a failure mode for small models.

---

### Evaluation

**Q: What does your benchmark actually prove?**

Short: Given correctly pre-extracted memory (oracle), the context builder preserves the right facts within a token budget better than a sliding window for superseded history and long-range facts.

Deep: The benchmark is Pipeline B — it does NOT measure extraction accuracy or downstream model answer accuracy. It answers: "if the extraction was perfect, does the packet contain the relevant information?" This isolates the context construction layer. Evidence: 36/54 = 0.67 for keyed vs 27/54 = 0.50 for last_k. The strongest distinction is superseded history: 6/6 vs 0/6.

Trap: Do NOT say "the benchmark proves the system extracts better than last_k." The extractor is not being tested. Oracle memory is injected directly.

---

**Q: 0.67 recall is not very high. Why is this useful?**

Short: The 0.67 is across all 54 evaluations including tight budget conditions. Within specific categories it's higher. More importantly, the comparison is against last_k's 0.50 — a 17-percentage-point improvement.

Deep: The number is from a bounded-budget experiment. At 70% budget the results converge. The strongest finding is superseded history: any system based on raw transcript access has 0% recall for superseded values (they fell out of the window); the keyed system has 100%. Whether 0.67 is "high enough" depends on the application — for a demo, it shows the approach works; for production, you'd want a larger evaluation.

---

**Q: Why is current-after-supersession tied?**

Short: After a supersession, the new value appears in both the keyed memory AND in recent dialogue (the switch happened recently). Both strategies can find it.

Deep: The benchmark evaluates at end-of-conversation. If the switch happened in the last few turns, last_k's recent dialogue window includes the relevant exchange. The keyed strategy stores the new ACTIVE value but the recent dialogue also contains it. Both find it. The advantage for keyed would be larger for decisions that were superseded many turns ago, outside the recent window — that scenario corresponds more to the superseded_history category (which shows 1.00 vs 0.00) than the current_after_supersession category.

---

### System Design

**Q: How would you scale this to 100k users?**

See Section 37.

Short: Replace SQLite with PostgreSQL, Streamlit with a FastAPI backend, add a task queue for background extraction, real auth for per-user isolation.

Trap: Don't claim the current system handles 100k users. It doesn't.

---

**Q: How would you integrate OpenAI/ChatGPT?**

Short: One new adapter file `openai_p.py` + one import line in `relay/providers/__init__.py`. OpenAI uses the same format as Groq and OpenRouter (already adapters), so large sections of `groq_p.py` or `openrouter_p.py` could be reused.

Deep: The adapter needs to implement `complete()`, `count_tokens()`, `available()`, and `limits()`. OpenAI has a dedicated token-counting endpoint (tiktoken or the API). The system prompt goes as a top-level parameter. The test suite would pick it up automatically via the adapter conformance tests.

---

### Testing

**Q: What does "1336 passed, 102 skipped" mean?**

Short: 1336 tests ran and passed; 102 were not executed because they require live API credentials or specific environment flags.

Deep: Skipped tests include live-provider conformance tests gated by `RELAY_LIVE_TESTS=1`, tests requiring specific API keys that aren't in the local environment, and quota-sensitive tests. Skipped is not the same as passed. The 102 skipped tests would run in CI with credentials configured.

---

**Q: Why not mock the database in tests?**

Short: The real SQLite in-memory database is fast, schema-enforcing, and catches real bugs. Mocking it would let schema drift go undetected.

Deep: The tests use `db.bootstrap(":memory:")` — a real SQLite connection with the full schema, just in-memory. This exercises real SQL, real foreign keys, and real index behavior. A mock database would create a divergence between what tests verify and what the production schema enforces.

---

### Deployment

**Q: Is your public password secure?**

Short: It prevents casual access and API quota consumption. It is not production-grade security.

Deep: `hmac.compare_digest` prevents timing attacks. The password lives only in the server environment — never in source code, Dockerfile, or logs. It fails closed if not configured. What it doesn't provide: per-user identity, brute-force protection, rate limiting.

Trap: Don't say "yes, it's secure." It's appropriate for a demo, not for production.

---

**Q: Why Streamlit?**

Short: Rapid prototyping, built-in chat components, Python-native, easy deployment to Render.

Deep: Streamlit's rerun model means every state change re-executes the script, which requires careful management of what's in session state. We encountered one real bug because of this (the error swallowing bug). For production, a proper frontend/backend split would be cleaner.

---

## SECTION 42 — ADVERSARIAL INTERVIEW QUESTIONS

**Q: Isn't this just a database in front of an LLM?**

The database part is true and not something to avoid. The interesting question is which database, storing what, with what semantics. A plain messages table is also "a database in front of an LLM." The contribution here is: structured semantic keys with explicit supersession semantics, token-budgeted packet assembly, and the empirical comparison. The architecture is ordinary; the application to provider-agnostic context management is the specific contribution.

---

**Q: Why do you need an LLM to extract keys? Couldn't you use rule-based extraction?**

Rule-based extraction works for structured inputs ("set datastore to X"). Natural language decisions don't always follow templates: "Actually, let's go with Mongo" requires understanding that this is a decision update, what it's updating, and that it supersedes the previous choice. An LLM handles this ambiguity. The downside: LLM extraction is non-deterministic and occasionally wrong. The `embed_system_in_user` bug showed this concretely.

---

**Q: Couldn't a long-context model make this unnecessary?**

For a single provider with a 1M+ token context window, yes — sending the whole transcript becomes feasible. But: (1) provider switching still requires external state, (2) cost scales with context length even if it fits, (3) the model still doesn't distinguish current from superseded state, and (4) not all providers offer million-token windows. The structured layer remains useful at the margins even for large-context models.

---

**Q: Your benchmark is synthetic. Why should I believe it?**

Fair criticism. The benchmark uses manually constructed conversation fixtures and oracle-injected memory. It does NOT use real user conversations. The numbers represent performance on these specific synthetic scenarios. I'd say: "The synthetic benchmark shows the mechanism works on representative scenarios and gives a controlled comparison with a reproducible baseline. For production confidence, you'd want human conversations and real extraction in the loop."

---

**Q: Why is current-state improvement only 0.83 vs 0.79?**

Because for decisions that are still being discussed in the recent dialogue window, both strategies find them. The keyed advantage is clearest for old superseded history (outside the window) and for tight budget conditions where structured compression beats raw dialogue.

---

**Q: If the extractor fails, isn't your entire system unreliable?**

The system degrades gracefully: conversations continue with stale memory rather than failing. The key-reuse rate metric provides an early warning of drift. Manual "Extract now" provides a recovery path. The failure mode is "slightly stale context," not "hard failure." That said, extraction reliability is a real limitation — it's LLM-dependent, and the Mistral bug showed that smaller models can fail silently until caught.

---

**Q: How is this different from LangChain memory?**

LangChain memory is a library that wraps a single provider and maintains conversation history. ContextRelay's distinct elements: (1) explicit supersession semantics — one current value per decision slot; (2) cross-provider portability — the memory layer is independent of any provider; (3) token-budgeted assembly with multiple content types; (4) structured audit trail with packet persistence; (5) empirical comparison against a named baseline.

---

**Q: Where is the machine learning contribution?**

There isn't one in the traditional sense. This is a systems/engineering project. The LLM is used as a tool (for extraction and for chat) — not trained or modified. The contribution is architectural: an external state management layer with specific semantics that enables a capability (provider-agnostic continuity) that doesn't exist in raw LLM APIs.

---

**Q: Where is the systems contribution?**

The systems contribution: (1) a provider abstraction with mechanical enforcement via the leakage test; (2) keyed memory with explicit supersession semantics in a relational store; (3) token-budgeted packet construction with cascade semantics; (4) session-safe public deployment with per-session isolation. None of these are published research results, but each represents a deliberate engineering decision with measurable tradeoffs.

---

## SECTION 43 — RESUME DEFENSE

### Safe claims

| Claim | Evidence | What NOT to claim |
|-------|----------|-------------------|
| "Built provider-agnostic context layer supporting 4 live LLM providers" | T1/T2 hard tests: all 4 providers reply and extract correctly | "Supports unlimited providers" |
| "Implemented semantic keyed memory with supersession and full audit trail" | store.py, test_slice1_dod.py, T3 hard test (3 supersessions verified) | "Invented new memory technique" |
| "Achieved 0.67 context recall vs 0.50 for last_k baseline on held-out benchmark" | results/retention_heldout.json — verified numbers | "Significant accuracy improvement"; "comprehensive evaluation" |
| "Demonstrated perfect superseded history retention (1.00 vs 0.00)" | results/retention_heldout.json, aggregate.superseded_history_recall | "Eliminated context loss" |
| "Deployed live on Render with password gate, session isolation, and turn cap" | render.yaml, Dockerfile, auth.py, live demo | "Production-ready security" |
| "1336 pytest tests passing with 0 failures" | Latest pytest run | "100% test coverage" |
| "Verified cross-provider context transfer across 12 provider combinations" | T4 hard test: 10 PASS, 2 RATE_LIMIT (quota, not logic) | "100% cross-provider success" |

---

## SECTION 44 — STAR STORIES

### Story A: Hardest Bug — Streamlit Error Swallowing

**Situation:** The chatbot was not replying. Users typed messages; nothing appeared in the UI. The provider was actually responding and the database was storing replies correctly.

**Task:** Diagnose why the provider was responding but the UI showed nothing.

**Action:** Traced the full request path. Discovered `st.rerun()` was called unconditionally after a try/except block. When `st.error()` rendered an error, `st.rerun()` fired immediately, re-executing the entire script before the error had been rendered to the browser. The error vanished before anyone could see it. Fixed by storing the error in `st.session_state["_chat_error"]` and displaying it at the top of the next render cycle, with `st.rerun()` only called on successful completion.

**Result:** Error messages now persist across reruns. Chat is reliable. Introduced the pattern of persisting error state across Streamlit reruns, which is reusable for any future Streamlit application.

**Lesson:** Framework-level execution models (Streamlit's rerun) create failure modes that don't exist in traditional web frameworks. Understanding the execution model is as important as understanding the application logic.

---

### Story B: Architecture Decision — Capability Flags vs. Vendor-Name Branching

**Situation:** Mistral-small-latest was returning empty arrays (`[]`) for extraction. The system worked for all other providers.

**Task:** Fix extraction for Mistral without breaking Groq and OpenRouter, and without introducing vendor-specific logic in the extraction module (which would fail the leakage test).

**Action:** Diagnosed the root cause: Mistral ignores structured instructions in the system role. Confirmed by testing combined vs. separate prompt formats. Considered two solutions: (1) add an `if provider.name == "mistral"` branch in `extract.py` — rejected because the leakage test would catch "mistral" as a vendor name; (2) add a capability flag `embed_system_in_user: bool = True` on the MistralProvider class, and check `getattr(provider, "embed_system_in_user", False)` in `extract.py`. Chose (2).

**Result:** Mistral extraction works. Groq and OpenRouter unaffected. No vendor name in extract.py. The capability-flag pattern is extensible — any future provider with the same quirk gets the fix for free.

**Lesson:** When a provider-specific behavior must be handled in a generic module, encode it as a capability on the provider object rather than a vendor-name branch. The leakage test forced the better design.

---

### Story C: Weaker Result Than Expected — current_after_supersession Tie

**Situation:** I expected the keyed strategy to outperform last_k on current_after_supersession recall. The supersession mechanism was designed exactly for this: track that the decision changed, present only the current value.

**Task:** Interpret the benchmark result where both strategies tied at 0.67 (6/9).

**Action:** Investigated the individual results. Found that the benchmark evaluates at the end of the conversation. In most cases, the supersession event happened in the last 10–20 turns — within the last_k window. Both strategies found the current value in the recent dialogue. The keyed strategy's advantage would be larger for decisions superseded many turns ago, but those scenarios fall into the superseded_history category (0 vs 6 hit) rather than current_after_supersession.

**Result:** Documented the finding honestly in the benchmark results. Updated the interpretation to note that the advantage is clearest for decisions that are outside the recent dialogue window, which corresponds to the superseded_history metric.

**Lesson:** Benchmark design matters as much as results. The current_after_supersession category was defined as "questions asking for the current value after a supersession event," which at end-of-conversation often means the switch was recent. A more adversarial benchmark would place the supersession event far from the end.

---

### Story D: Deployment Issue — render.yaml Model Vars Overwriting Dashboard

**Situation:** After updating `render.yaml` to configure environment variables, the model names (e.g., `GROQ_MODEL=openai/gpt-oss-20b`) were being overwritten on every deploy back to values committed in the YAML file. This meant manual dashboard changes were lost on each redeploy.

**Task:** Allow Render dashboard users to update model vars without having them overwritten by `render.yaml` on each deploy.

**Action:** Changed model vars from `value: "..."` to `sync: false` in `render.yaml`. The `sync: false` flag tells Render to read the value from the dashboard environment and never overwrite it from the YAML file.

**Result:** Model vars are now managed in the Render dashboard. Deploys do not clobber them. Infrastructure config (RELAY_PUBLIC, RELAY_PUBLIC_MAX_TURNS) is still committed in YAML for reproducibility; secrets and model selection are dashboard-managed.

**Lesson:** Infrastructure-as-code tooling often has two distinct behaviors: values to commit (reproducible config) and values to manage (secrets, tunable parameters). Always understand which category each env var belongs to before committing it.

---

## SECTION 45 — FILE-BY-FILE STUDY GUIDE

| File | Purpose | What to understand | Possible interview question |
|------|---------|-------------------|----------------------------|
| `relay/engine.py` | Orchestrates one turn | `run_turn()` 5 steps; `maybe_extract()` error handling; `last_provider()` for switch detection | "Walk me through what happens when a user sends a message." |
| `relay/db.py` | Schema + SQL helpers | 6 tables; append-only messages; migration pattern for artifact_ids_json | "Why is messages append-only?" |
| `relay/models.py` | Dataclasses | ITEM_TYPES, ITEM_STATUSES, Packet fields (turns vs. system vs. rendered_text) | "What's the difference between system and rendered_text in a Packet?" |
| `relay/context/builder.py` | Packet assembly | SPLIT budget, item selection loop, cascade, `_fits()` vs `_measure()`, full_transcript vs last_k | "How does token budgeting work?" |
| `relay/context/render.py` | Section formatting | SECTION_ORDER, PREAMBLE text, render_item (rejected alternatives), coverage_line | "Why is section order load-bearing?" |
| `relay/memory/store.py` | Keyed upsert/supersession | KEY_PATTERN, upsert() 3 branches, apply_all() atomicity, key_reuse_rate | "How does supersession work?" |
| `relay/memory/extract.py` | LLM extraction | build_prompt(), parse() strict JSON, embed_system_in_user branch, WINDOW/EVERY constants | "Why is extraction done every 10 messages and not every message?" |
| `relay/providers/base.py` | Provider contract | Provider Protocol, ProviderError, normalize(), enforce_alternation() | "What is the provider interface?" |
| `relay/providers/mistral_p.py` | Mistral adapter | embed_system_in_user flag; why it exists | "What was the Mistral extraction bug?" |
| `relay/providers/mock_p.py` | Offline provider | _lookup() keyword search, _normalize_line() echo filtering | "Why does the mock exclude the current question from retrieval?" |
| `relay/app.py` | Streamlit UI | Error handling pattern (_chat_error), turn limit check order, Context Inspector sidebar | "Why is the turn limit checked before the provider call?" |
| `relay/auth.py` | Password gate | hmac.compare_digest, fail-closed, gate_configured() | "Why hmac.compare_digest instead of ==?" |
| `tests/test_no_provider_leakage.py` | Architecture test | FORBIDDEN list, greps all non-provider files | "How do you ensure vendor logic stays in adapters?" |
| `tests/test_slice1_dod.py` | Supersession DoD | StagedProvider pattern, run_scripted(), "Conversation window:" marker | "How do you test supersession without live APIs?" |
| `scripts/measure_context_retention.py` | Offline benchmark | Pipeline B (oracle memory), 54 evaluations, scoring logic | "What does your benchmark actually measure?" |

---

## SECTION 46 — CODE WALKTHROUGH ORDER

> "Open the repository and show me the important code."

**Recommended order:**

1. **`relay/engine.py`** — `run_turn()` (lines 24–57): 13 lines that orchestrate everything. Show the 5 steps.

2. **`relay/context/builder.py`** — `build()` (lines 116–258): token budget allocation, item selection loop, cascade arithmetic, strategy dispatch.

3. **`relay/memory/store.py`** — `upsert()` (lines 197–236): the three branches (inserted / unchanged / superseded). Show the atomicity.

4. **`relay/memory/extract.py`** — `build_prompt()` (lines 145–159) and the `embed_system_in_user` branch (lines 279–283). Explain the capability-flag pattern.

5. **`relay/db.py`** — show the `SCHEMA` string (lines 17–90), emphasizing messages append-only comment and the `memory_items` index.

6. **`relay/providers/base.py`** — the `Provider` Protocol (lines 27–53). Three methods. ProviderError normalization.

7. **`relay/providers/mock_p.py`** — `_lookup()` (lines 91–119): keyword search, echo filtering. Explains why it answers from context not a canned response.

8. **`relay/app.py`** — the error handling pattern (lines 259–326): `_chat_error` pop pattern, turn limit check before provider call, `st.rerun()` placement.

9. **`tests/test_no_provider_leakage.py`** — the architecture enforcement test. FORBIDDEN list, parametrize over all guarded files.

10. **`scripts/measure_context_retention.py`** — the docstring (lines 2–22): what it measures, what it doesn't, why oracle memory.

---

## SECTION 47 — TERMINOLOGY CHEAT SHEET

| Term | Project-specific meaning |
|------|--------------------------|
| **context packet** | The assembled, token-budgeted input sent to an LLM for one turn. Contains system context (preamble, memory items, artifacts) and turn-tagged dialogue. Persisted to `context_packets` table as an audit record. |
| **keyed memory** | The structured memory layer: decisions and facts stored in `memory_items` with dotted-lowercase slot names (keys). One ACTIVE row per key. |
| **supersession** | The event when a decision changes: the old row is marked SUPERSEDED with `superseded_by→new_id`; the new row becomes ACTIVE. The slot now holds exactly one current value. |
| **provenance** | Traceability: which message (`source_message_id`) triggered a memory item; which packet contained which items (`selected_item_ids`); timestamps on all writes. |
| **context budget** | The maximum token count allowed for a packet. Set by the user (default 24,000). The builder allocates this across sections: 5% context, 20% artifacts, 45% dialogue, 25% items, 5% slack. |
| **last_k** | A context strategy that takes only the most recent k messages. The named baseline in the benchmark. |
| **current state** | The ACTIVE value in a memory slot — what is true right now. Represented by `status=ACTIVE` rows. |
| **long-range recall** | The benchmark category for facts stated early in the conversation (outside the recent dialogue window). These can only be recovered via the keyed memory store. |
| **artifact** | A named file associated with a project (`architecture.md`, `schema.sql`). Versioned, focusable, token-budgeted when included in a packet. |
| **provider adapter** | A class in `relay/providers/` that wraps one LLM vendor's API. Absorbs all vendor-specific quirks. Implements `complete()`, `count_tokens()`, `available()`, `limits()`. |
| **extraction** | The process of calling an LLM on the last 14 messages and asking it to return a JSON array of durable memory items. Runs every 10 messages. |
| **rendered_text** | The full audit-friendly text of a packet: all sections including dialogue in one readable string. Stored in `context_packets`. NOT the exact wire format sent to the API. |
| **golden fixture** | A pre-recorded conversation + expected extraction output. Used in `tests/test_extract_golden.py` to catch extraction regressions. |
| **held-out fixture** | A benchmark conversation never used during development. Three fixtures: arch scenario, ML experiment scenario, debugging scenario. |
| **rate limit** | An HTTP 429 or quota-exhausted response from a provider API. Recorded as `RATE_LIMIT` status in the hard test harness — not a code failure. |

---

## SECTION 48 — NUMBERS TO REMEMBER

| Number | What it represents | Worth mentioning? |
|--------|--------------------|-------------------|
| **1336** | pytest tests passing, 0 failed | Yes — shows disciplined testing |
| **102** | pytest tests skipped (credentials/live) | Mention alongside 1336; skipped ≠ passed |
| **18** | Unique questions in held-out benchmark | Yes — clarify it's not 54 independent questions |
| **54** | Question-budget evaluations (18 × 3) | Yes — with explanation |
| **0.67 vs 0.50** | Overall context recall, keyed vs last_k | Yes — the headline number |
| **1.00 vs 0.00** | Superseded history recall | Yes — the strongest finding |
| **0.83 vs 0.79** | Current-state recall | Mention with appropriate hedging |
| **7** | Number of registered provider adapters | Mention when discussing extensibility |
| **4** | Live cloud providers in hosted demo | Yes |
| **6** | Tables in the SQLite schema | Useful for DB design questions |
| **10** | Extraction every N messages (EVERY) | Context for extraction design questions |
| **14** | Extraction window size (WINDOW) | Context for overlap/cadence questions |
| **24,000** | Default token budget (DEFAULT_BUDGET) | Context for budget questions |
| **20** | Default public turn cap | Demo/deployment questions |

**Numbers that matter most in an interview:** 1336 passed, 0.67 vs 0.50, 1.00 vs 0.00, 4 live providers, 18 questions (not 54 independent).

---

## SECTION 49 — THINGS I MUST NOT SAY

| ❌ Wrong statement | ✓ Correct version |
|-------------------|-------------------|
| "We transfer memory directly between LLMs." | "We store state externally and reconstruct it as text for each provider." |
| "The benchmark proves extraction accuracy." | "The benchmark measures context construction quality assuming correct extraction (oracle memory). It does not test extraction." |
| "We tested 54 independent questions." | "We tested 18 unique questions at 3 budget levels each = 54 question-budget evaluations." |
| "ContextRelay always beats full transcript." | "At tight budgets and for superseded history, the keyed approach outperforms last_k. At 70% budget, they converge." |
| "The inspector shows the exact raw HTTP payload." | "rendered_text is the canonical readable audit representation. The wire format varies by provider." |
| "The public demo has production-grade auth." | "The password gate prevents casual access and API quota abuse. It is not production-grade security." |
| "Every hard-test case passed without provider limitations." | "T1–T3 and T5–T8 passed. T4 had 2 RATE_LIMIT cases due to OpenRouter free-tier daily quota. T7 had 1 SKIP_PROVIDER case because 3 providers ran out of quota in the same session." |
| "The system eliminates context loss." | "The system reduces context loss for structured decisions, especially superseded ones. Long-range facts still only recover at 0.42." |
| "We measured 54 independent experiments." | "We measured 18 questions across 3 budget levels — not 54 independent experiments." |
| "Mistral works just like other providers." | "Mistral-small-latest required an `embed_system_in_user` workaround because it ignores complex instructions in the system role." |

---

## 5-MINUTE PRE-INTERVIEW REVISION SHEET

---

### One-line problem
User switches LLM providers; new provider knows nothing about previous project decisions. ContextRelay maintains external structured state so the switch is seamless.

### Architecture
User → Streamlit → `engine.run_turn()` → message stored → `builder.build()` → token-budgeted packet (memory + recent dialogue + artifacts) → provider → reply stored. Every 10 messages, `maybe_extract()` calls LLM to update keyed memory.

### One example
Start with Gemini: "Use PostgreSQL." "Actually switch to MongoDB." Extract. Switch to Mistral. Ask "What DB are we using?" Mistral answers "MongoDB" — not because it remembers, but because ContextRelay reconstructed the context.

### Strongest result
Superseded history recall: **1.00 (6/6)** for keyed memory vs **0.00 (0/6)** for last_k sliding window. This is the clearest mechanical distinction.

### Biggest limitation
Extraction quality depends on the LLM. Mistral-small-latest returned empty results until `embed_system_in_user` workaround. No extraction accuracy benchmark exists yet.

### Biggest design decision
Capability-based provider behavior flags (`embed_system_in_user`) instead of vendor-name branching in extraction code. Enforced by the provider-leakage test.

### Hardest bug
`st.rerun()` after `st.error()` wiped the error before it rendered. Fix: store error in `st.session_state["_chat_error"]`; display and pop on next render cycle.

### Future work (top 3 to mention)
1. Streaming responses
2. Background async extraction queue
3. Real per-user authentication + PostgreSQL for multi-user persistence

### 30-second pitch
"ContextRelay stores project decisions in a structured database. When you switch LLM providers, it rebuilds the relevant context and sends it to the new provider as text. The strongest result: it retains all superseded decision history that a sliding-window approach misses entirely."

### 5 numbers to remember
- **1336** tests passing, 0 failed
- **0.67 vs 0.50** overall context recall
- **1.00 vs 0.00** superseded history recall
- **18** unique questions in the held-out benchmark
- **4** live cloud providers tested

---

*End of CONTEXTRELAY_INTERVIEW_PREP.md*
