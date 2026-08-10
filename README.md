# Context Relay

Provider-agnostic conversational memory: keyed, superseding context packets that survive a model switch.

> **Status: Slice 0 (skeleton) complete and verified against a live API.**
> 802 offline tests pass with zero network calls; 9/9 live checks pass against
> Gemini. Keyed memory and supersession are Slice 1; the inspector and the
> measured results table land in Slices 2–3. This README is a placeholder — the
> real one is Slice 4, and leads with the results table.

```
$ python scripts/verify_live.py --provider gemini
  PASS credentials present            -- model gemini-3.5-flash-lite
  PASS completes and reports usage    -- 12 in / 1 out
  PASS system prompt is honored       -- BANANA
  PASS multi-turn history is carried  -- HALIBUT
  PASS normalizes same-role runs      -- 4
  PASS token count within 5%          -- counted 282, billed 288 (0.98x)
  PASS vendor errors are normalized   -- gemini: 404 NOT_FOUND
  PASS engine round-trip persists     -- 2 packets, 135 tok, reply 'PostgreSQL'
  PASS budget accounting is sane      -- last_k fitted to 999 tok in 20 turns
9/9 checks passed in 7.3s
```

## What works right now

A persisted conversation that can be carried by any registered provider, switched mid-stream, with one auditable context packet stored per turn.

- Six-table SQLite schema, `messages` append-only as the source of truth
- Adapter registry — Anthropic, Google, and an offline Mock; adding a provider is one file plus one import line
- `full_transcript` and `last_k` packet strategies, budgeted with a safety margin when a provider can't count tokens exactly
- Streamlit chat UI whose provider dropdown is built from the registry, greying out adapters with no credentials

## Setup

```bash
git clone <repo> && cd context-relay
pip install -e ".[dev]"
cp .env.example .env        # add ANTHROPIC_API_KEY and/or GOOGLE_API_KEY
streamlit run relay/app.py
```

`.env` must sit next to `pyproject.toml`; `relay/__init__.py` loads it on import.
Run `python scripts/verify_live.py` first — it prints exactly which file it read
and which adapters came back configured, which is faster than guessing why a
provider is greyed out.

No keys? The `mock` adapter needs none and runs the whole loop offline.

Behind a SOCKS proxy, the vendor SDKs need `pip install "httpx[socks]"`.

## Verifying Slice 0

```bash
pytest                                   # 823 tests, no network required
RELAY_LIVE_TESTS=1 pytest                # adds live API conformance checks
python scripts/verify_live.py            # live correctness report per provider
python scripts/slice0_demo.py            # 40 turns across three adapters, prints the DoD checklist
```

The adapter tests construct real `google.genai.types` and `anthropic.types`
objects and stub only the transport, so an SDK field rename fails on the next
`pip install -U` rather than at the first live call.

## Layout

```
relay/
  db.py            schema DDL, connect(), query helpers
  models.py        dataclasses mirroring the six tables
  engine.py        one turn: store, build, call, store
  providers/       base.py (Protocol + normalization), registry, three adapters
  context/         builder.py (packet assembly), render.py (section order)
  app.py           Streamlit UI
tests/             schema roundtrip, adapter conformance, leakage, token estimates, DoD
scripts/           slice0_demo.py
```

## The one design claim worth checking

Vendor names appear only inside `relay/providers/`. `tests/test_no_provider_leakage.py` greps for them everywhere else and fails the build if one escapes. If that test ever needs weakening, the abstraction has failed and adding the fourth provider will hurt.
# context-relay
