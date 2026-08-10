# Slice 1 — Keyed memory and supersession

The slice that makes this a project rather than a chatbot.

**Target: 5 evenings.** Original deadline 2 Sep; Slice 0 landed 8 Aug against a
26 Aug target, so there is real slack. Spend it on the key-reuse metric, not on
scope.

---

## Three decisions, confirmed

Do not revisit these mid-build, in the spirit of the locked table in the main
build plan.

| Choice | Decision | Why |
|---|---|---|
| Scope of "phase 2" | Slice 1 only | Slice 2's inspector has nothing to inspect without keyed memory, and merging the two removes the timebox that stops the inspector absorbing a week. |
| Extraction model | `RELAY_EXTRACT_MODEL`, defaulting to a pro-tier model; chat stays on `gemini-3.5-flash-lite` | Extraction fires once per ten messages, so the cost delta is ~a tenth of chat spend. It buys strict-JSON reliability and verbatim key reuse — the two things a lite model gets subtly wrong. |
| Offline test strategy | Golden fixtures, recorded once and replayed | Keeps the suite at zero network calls. A change in extraction behaviour then shows up as a reviewable diff rather than as a silently different test run. |

---

## What already exists

Slice 0 left more scaffolding in place than the original plan assumed. Slice 1
fills it rather than creating it.

- `memory_items` table with the `(project_id, key, status)` index — unused so far
- `render.py` already declares the full `SECTION_ORDER`; seven sections render
  as nothing because nothing populates them
- `builder.py` assembles `PREAMBLE` and `COVERAGE` only, and `Packet.selected_item_ids`
  is always `[]`
- `last_k` already fits to budget by shrinking its window; `full_transcript`
  deliberately does not

**New files: two.** `relay/memory/store.py`, `relay/memory/extract.py`.
**Modified: two.** `relay/context/builder.py`, `relay/app.py`.
That keeps the repo at 16 source files, under the twenty-file line.

---

## Order of work

Dependency order, and also confidence order — each step is verifiable before the
next one starts.

### 1. `store.py` — no LLM, fully offline (1 evening)

Pure functions over SQLite. Lands and is proven before any model is involved,
which means every later failure is attributable to the extractor rather than to
the storage layer.

```python
active_items(conn, project_id)            -> list[MemoryItem]
upsert(conn, project_id, item, source_id) -> ("inserted"|"unchanged"|"superseded", id)
resolve(conn, project_id, key, resolution) -> id | None   # OPEN_QUESTION, TASK
key_list(conn, project_id)                -> list[str]    # the drift dump
```

The upsert path is exactly the plan's:

```
existing = ACTIVE row for (project_id, key)
  none                      -> INSERT as ACTIVE
  body unchanged (normalized) -> no-op, do not churn
  body changed              -> INSERT new ACTIVE, mark old SUPERSEDED -> new_id
```

`normalize()` for the comparison is whitespace-collapsed, case-folded, trailing
punctuation stripped. Anything more clever risks treating a real revision as a
no-op, which is a silent memory loss — the failure mode with no symptom.

`RESOLVED` is reached only through `resolves_key`, never through the upsert path.

**Tests:** `test_supersede`, `test_no_churn`, plus a matrix over the six item
types and four statuses. Roughly 60 cases, all offline.

### 2. `extract.py` — prompt, parse, validate (2 evenings)

Takes a `Provider` instance. No vendor names, no new adapter code — it reuses
the registry, so `test_no_provider_leakage` covers it for free.

Three inputs, per the plan:

1. messages `[n-13, n]` verbatim — a three-message overlap so decisions that
   straddle a boundary are not lost. The keyed upsert makes re-extraction a
   no-op, so the overlap costs nothing.
2. **the project's current ACTIVE items as `(type, key, title, body)`** — this
   is the whole mechanism. Without it the model writes a fresh read of the
   conversation; with it the model writes a diff.
3. the key convention, stated as a rule: *reuse an existing key verbatim if the
   new statement occupies the same slot; mint a new key only when none fits.*

Output is a strict JSON array. The parser is defensive in one direction only:
it strips code fences and leading prose, then requires valid JSON. A malformed
extraction is **dropped and logged, never partially applied** — a half-applied
extraction leaves the store in a state no test describes.

Validation before anything touches the database: type in the vocabulary, key
matches `^[a-z0-9]+(\.[a-z0-9_]+)*$`, importance 1–5, title non-empty.

**Keeping the suite offline.** The extractor is the first component that needs a
model, and the offline suite is currently at 802 tests and zero network calls.
That property is worth preserving:

- a `ScriptedProvider` test double returning canned JSON, for parser and
  validator tests
- **golden fixtures**: real extractor output for three conversations, recorded
  once by `scripts/record_extractions.py` and checked in. `test_extract_golden`
  replays them. Refreshing them is a deliberate, reviewable diff — which is the
  point, because a change in extraction behaviour should show up as a diff and
  not as a silently different test run.

### 3. Section assembly under budget (1 evening)

The empty sections get filled, and `token_count <= budget` becomes a real
constraint rather than a flag. Split from the plan:

| Section | Share |
|---|---|
| preamble + preferences | 5% |
| artifacts | 20% (reserved; unused until Slice 2) |
| recent dialogue | 45% |
| memory items | 25% |
| slack | 5% |

Leftover cascades into more verbatim turns. Items are selected by
`importance DESC, updated_at DESC` within the item budget; `selected_item_ids`
stops being `[]` and starts being the audit record the inspector reads.

Ordering is already correct in `render.py` and does not change: stable content
first so it stays cacheable, critical content last where attention is strongest.

### 4. Trigger and metric (1 evening)

Extraction fires every 10 messages and on demand before a provider switch. It
blocks the turn it runs on — one extra call every tenth turn. Acceptable for
the MVP; if it becomes annoying it moves to a background thread, not to a queue.

`key_reuse_rate` is logged on every extraction: reused keys / total extracted.
**This is a metric to watch, not a smoke test.** The threshold is ≥80% over a
60-turn fixture.

---

## Definition of done

Straight from the plan, unchanged:

1. Scripted conversation: choose Mongo → discuss for 15 turns → switch to
   Postgres. Afterwards `datastore.primary` has **exactly one ACTIVE row**
   (Postgres) and **one SUPERSEDED row** (Mongo) with a valid `superseded_by`.
2. The rendered packet contains Postgres and does **not** contain Mongo as a
   current fact — only as a rejected alternative inside the active decision.

Both run as tests, and the second is the one that actually matters: a store that
supersedes correctly but renders both values has not solved anything.

---

## Tests

| Test | What it protects |
|---|---|
| `test_supersede` | one ACTIVE, one SUPERSEDED, pointer correct |
| `test_no_churn` | re-extracting an identical decision creates no row |
| `test_extract_golden` | three fixtures, expected `(type, key)` pairs |
| `test_key_reuse_rate` | ≥80% over 60 turns — the drift alarm |
| `test_packet_under_budget` | pulled forward from Slice 2; sections now have real content |
| `test_no_partial_extraction` | malformed JSON leaves the store untouched |
| `test_rejected_alternative_is_not_a_current_fact` | DoD #2, as an assertion |

Existing invariants that must keep holding: zero network calls offline, no
vendor names outside `relay/providers/`, section order stable, `system` free of
dialogue.

---

## Risks

**Key drift — the one that can quietly invalidate the project.** The extractor
invents `db.choice` on Tuesday and `datastore.primary` on Thursday; supersession
stops firing and two contradictory rows are both ACTIVE. Nothing errors. The
packet just starts contradicting itself.

Three mitigations, in order of how much they actually help: pass active items
into every prompt (structural), log the reuse rate every run (detective), dump
the full key list when it looks off (diagnostic). If reuse drops below 80%, stop
and look at the keys before writing more code.

**Strict JSON on a lite model.** Mitigated by the separate extraction model. If
you keep one model, expect to spend an evening on parser tolerance instead —
which is the worse trade, because a tolerant parser hides drift.

**Silent no-ops.** An over-eager `normalize()` in the upsert comparison treats a
real revision as unchanged. This loses memory with no error and no log line.
Keep the comparison dumb.

---

## Not in this slice

`segments`, `embeddings`, vector anything, BM25, MMR, artifact write-path,
auto-capture of code from responses, failover, background extraction. Each has a
December slot or no slot.
