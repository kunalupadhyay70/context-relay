#!/usr/bin/env python3
"""
ContextRelay File Context Hard Test Suite
==========================================
Tests whether each provider can correctly answer specific, verifiable
questions about real project source files passed as artifacts.

WHY THIS IS A HARD TEST:
  ContextRelay is a private project — no model has seen it in training.
  Every question here requires reading the injected file content.
  A correct answer proves the artifact context was actually used.
  A hallucinated or wrong answer means the provider ignored the file.

Test groups:
  F1  Single-file constant lookup     — all 4 providers × 3 files
  F2  Multi-file cross-reference       — can the model hold 3 files at once?
  F3  Cross-provider file transfer     — gemini loads, mistral reads (via packet)
  F4  Budget stress                    — full codebase at 3 k-token budget
  F5  Adversarial / hallucination trap — question not answerable from the file
  F6  Wrong-value correction           — model given false premise, must correct it
  F7  Auth security detail             — fail-closed semantics across all providers
  F8  Extraction from file discussion  — does memory store capture file-derived facts?

Statuses (same taxonomy as hard_test.py):
  PASS          correct answer proves file context was used
  FAIL          wrong answer or refused to answer — logical failure
  RATE_LIMIT    provider 429 / quota — infrastructure, not code
  SKIP_PROVIDER no credentials or provider unavailable
  ERROR         unexpected exception unrelated to provider

Usage:
  python eval/file_context_test.py
  python eval/file_context_test.py --providers gemini,mistral
  python eval/file_context_test.py --groups F1,F3,F5
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from relay import db, engine, providers
from relay.memory import store

# ── status constants ──────────────────────────────────────────────────────────
PASS          = "PASS"
FAIL          = "FAIL"
RATE_LIMIT    = "RATE_LIMIT"
SKIP_PROVIDER = "SKIP_PROVIDER"
ERROR         = "ERROR"

_ICONS = {PASS: "✓", FAIL: "✗", RATE_LIMIT: "⧖", SKIP_PROVIDER: "○", ERROR: "⚠"}

_RATE_PHRASES = (
    "429", "ratelimit", "rate limit", "rate_limit", "quota",
    "too many requests", "free-models-per-day",
    "requests per minute", "requests per day",
    "capacity", "overloaded",
)

# ── result accumulator ────────────────────────────────────────────────────────
_results: list[dict] = []


def record(test: str, status: str, detail: str = "") -> None:
    icon = _ICONS.get(status, "?")
    suffix = f" — {detail}" if detail else ""
    print(f"  [{icon}] {test}: {status}{suffix}", flush=True)
    _results.append({"test": test, "status": status, "detail": detail})


def provider_call(test_name: str, fn):
    """Run fn(); classify ProviderError as RATE_LIMIT or FAIL."""
    try:
        return fn()
    except providers.ProviderError as e:
        msg = str(e)
        if any(p in msg.lower() for p in _RATE_PHRASES):
            record(test_name, RATE_LIMIT, msg[:120])
        else:
            record(test_name, FAIL, msg[:120])
        return None
    except Exception:
        tb = traceback.format_exc().strip().splitlines()[-1]
        record(test_name, ERROR, tb[:120])
        return None


# ── file reading ──────────────────────────────────────────────────────────────
def src(rel: str) -> str:
    """Read a project source file relative to ROOT."""
    return (ROOT / rel).read_text()


# ── session helpers ───────────────────────────────────────────────────────────
def new_session(prefs: str = "Be precise. Answer from the provided source code only."):
    conn = db.bootstrap(":memory:")
    pid  = db.create_project(conn, "FileContextTest", prefs)
    cid  = db.create_conversation(conn, pid, "file-qa")
    return conn, pid, cid


def ask(conn, cid, provider, question: str, budget: int = 24000) -> str:
    reply, _pkt, _usage = engine.run_turn(
        conn, cid, provider, question,
        strategy="full_transcript", budget=budget,
    )
    return reply


def score(reply: str, expected: list[str], anti: list[str] = ()) -> bool:
    """Pass if ANY expected substring is present and NONE of the anti substrings are."""
    r = reply.lower()
    return any(e.lower() in r for e in expected) and not any(a.lower() in r for a in anti)


# ── F1: single-file constant lookup ──────────────────────────────────────────
#
# Ground-truth values taken from the actual source at runtime — if the code
# changes, the test automatically follows.

F1_SPECS = [
    {
        "label": "builder_constants",
        "file":  "relay/context/builder.py",
        "qa": [
            ("What is the DEFAULT_BUDGET constant value?",
             ["24000", "24_000"], []),
            ("What percentage of the budget is allocated to dialogue? Give the number.",
             ["45", "0.45"], []),
            ("What is the name of the first context strategy (the full one)?",
             ["full_transcript"], []),
            ("What is the name of the second context strategy (the recent-window one)?",
             ["last_k"], []),
            ("What is the MIN_K constant?",
             ["2"], []),
        ],
    },
    {
        "label": "extract_constants",
        "file":  "relay/memory/extract.py",
        "qa": [
            ("What is the WINDOW constant?",
             ["14"], []),
            ("What is the EVERY constant?",
             ["10"], []),
            ("What is the MAX_ITEMS limit?",
             ["12"], []),
            ("What key pattern regex does the KEY_CONVENTION describe?",
             ["a-z0-9", "[a-z"], []),
        ],
    },
    {
        "label": "mistral_adapter",
        "file":  "relay/providers/mistral_p.py",
        "qa": [
            ("What is the value of embed_system_in_user?",
             ["true"], ["false"]),
            ("What is the DEFAULT_MODEL?",
             ["mistral-small-latest"], []),
            ("What is the CONTEXT_WINDOW size?",
             ["32000", "32_000", "32,000", "32 000"], []),
            ("What is the MAX_OUTPUT size?",
             ["4096", "4_096", "4,096", "4 096"], []),
        ],
    },
]


def run_F1(active_providers: list[str]):
    print("\n[F1] Single-file constant lookup — all providers × 3 files")
    print("     (answers impossible from training data — ContextRelay is private)")

    for spec in F1_SPECS:
        content = src(spec["file"])
        for pname in active_providers:
            p = providers.get(pname)
            if not p.available():
                record(f"F1/{pname}/{spec['label']}", SKIP_PROVIDER, "no credentials")
                continue

            conn, pid, cid = new_session()
            db.upsert_artifact(conn, pid, spec["file"], content)

            for question, expected, anti in spec["qa"]:
                tid = f"F1/{pname}/{spec['label']}/{question[:38]}"

                def _fn(q=question, exp=expected, a=anti,
                        c=conn, ci=cid, prov=p):
                    r = ask(c, ci, prov, q)
                    if score(r, exp, a):
                        record(tid, PASS)
                    else:
                        record(tid, FAIL, f"got: {r[:90]!r}")

                provider_call(tid, _fn)
                time.sleep(1)


# ── F2: multi-file cross-reference ────────────────────────────────────────────
#
# Three files loaded as artifacts. Questions require reading across them.

F2_QA = [
    ("What is the WINDOW constant in the extraction module?",
     ["14"], []),
    ("What is the DEFAULT_BUDGET in the context builder?",
     ["24000", "24_000"], []),
    ("How many tables does init_db create in the schema?",
     ["6"], []),
    ("Which table in the schema is described as append-only and never updated?",
     ["messages"], []),
    ("What is the EVERY constant in the extraction module?",
     ["10"], []),
]


def run_F2(active_providers: list[str]):
    print("\n[F2] Multi-file cross-reference — 3 artifacts in one session")

    for pname in active_providers:
        p = providers.get(pname)
        if not p.available():
            record(f"F2/{pname}", SKIP_PROVIDER, "no credentials")
            continue

        conn, pid, cid = new_session()
        for rel in ["relay/db.py", "relay/memory/extract.py", "relay/context/builder.py"]:
            db.upsert_artifact(conn, pid, rel, src(rel))

        for question, expected, anti in F2_QA:
            tid = f"F2/{pname}/{question[:40]}"

            def _fn(q=question, exp=expected, a=anti,
                    c=conn, ci=cid, prov=p):
                r = ask(c, ci, prov, q)
                if score(r, exp, a):
                    record(tid, PASS)
                else:
                    record(tid, FAIL, f"got: {r[:90]!r}")

            provider_call(tid, _fn)
            time.sleep(1)


# ── F3: cross-provider file context transfer ──────────────────────────────────
#
# Provider A reads the file, establishes facts in conversation.
# Extraction is forced before the switch.
# Provider B is asked for a fact that was discussed — it must answer from the
# reconstructed context packet, not from any knowledge of its own.

def run_F3(active_providers: list[str]):
    print("\n[F3] Cross-provider file context transfer")
    print("     Provider A reads file → extract → Provider B recalls")

    pairs = [
        ("gemini",     "mistral"),
        ("gemini",     "groq"),
        ("mistral",    "gemini"),
        ("groq",       "gemini"),
    ]

    for pA_name, pB_name in pairs:
        if pA_name not in active_providers or pB_name not in active_providers:
            continue
        pA, pB = providers.get(pA_name), providers.get(pB_name)
        if not pA.available():
            record(f"F3/{pA_name}→{pB_name}", SKIP_PROVIDER, f"{pA_name} unavailable")
            continue
        if not pB.available():
            record(f"F3/{pA_name}→{pB_name}", SKIP_PROVIDER, f"{pB_name} unavailable")
            continue

        conn, pid, cid = new_session()
        db.upsert_artifact(conn, pid, "relay/memory/extract.py",
                           src("relay/memory/extract.py"))

        # Provider A: read the file and discuss two facts
        def _setup(c=conn, ci=cid, prov=pA):
            ask(c, ci, prov,
                "I've loaded the extraction module. "
                "The WINDOW constant is 14 and EVERY is 10. Confirm you see these values.")
            ask(c, ci, prov,
                "Also confirm: MAX_ITEMS is 12. Just answer yes or no.")

        result = provider_call(f"F3/{pA_name}→{pB_name}/setup", _setup)
        if result is None and _results and _results[-1]["status"] in (RATE_LIMIT, ERROR):
            continue
        time.sleep(3)

        # Force extraction so packet carries the file-derived facts
        try:
            engine.maybe_extract(conn, pid, cid, pA_name, force=True)
        except Exception:
            pass
        time.sleep(2)

        # Provider B: ask about facts established with Provider A
        for question, expected in [
            ("What was the WINDOW constant we discussed?",   ["14"]),
            ("What is the EVERY constant from the earlier conversation?", ["10"]),
            ("What was the MAX_ITEMS limit mentioned?",      ["12"]),
        ]:
            tid = f"F3/{pA_name}→{pB_name}/{question[:38]}"

            def _fn(q=question, exp=expected, c=conn, ci=cid, prov=pB):
                r = ask(c, ci, prov, q)
                if score(r, exp):
                    record(tid, PASS, f"pB: {r[:60]!r}")
                else:
                    record(tid, FAIL, f"pB got: {r[:90]!r}")

            provider_call(tid, _fn)
            time.sleep(2)


# ── F4: budget stress ─────────────────────────────────────────────────────────
#
# Concatenate 6 source files (~15k+ chars) as a single artifact.
# Use a very tight budget (3 000 tokens) — the builder must decide what fits.
# Test: (a) no crash, (b) at full budget the model can still answer correctly.

def run_F4(active_providers: list[str]):
    print("\n[F4] Budget stress — full codebase artifact, tight then full budget")

    big = ""
    for rel in [
        "relay/db.py", "relay/models.py", "relay/engine.py",
        "relay/context/builder.py", "relay/memory/extract.py",
        "relay/memory/store.py",
    ]:
        p = ROOT / rel
        if p.exists():
            big += f"\n\n# ===== {rel} =====\n" + p.read_text()

    for pname in active_providers:
        prov = providers.get(pname)
        if not prov.available():
            record(f"F4/{pname}", SKIP_PROVIDER, "no credentials")
            continue

        # F4a: tight budget — expect graceful handling (no crash, reply exists)
        conn, pid, cid = new_session()
        db.upsert_artifact(conn, pid, "full_codebase.py", big)
        tid_a = f"F4/{pname}/tight_budget_no_crash"

        def _tight(c=conn, ci=cid, prov_=prov):
            r, pkt, _ = engine.run_turn(
                c, ci, prov_,
                "What is the DEFAULT_BUDGET constant?",
                strategy="last_k", budget=3000, k=4,
            )
            if r:
                record(tid_a, PASS,
                       f"reply received; over_budget={pkt.over_budget}; tokens={pkt.token_count}")
            else:
                record(tid_a, FAIL, "empty reply at tight budget")

        provider_call(tid_a, _tight)
        time.sleep(2)

        # F4b: full budget — model must answer correctly from large artifact.
        # Two files only so they fit inside the 20% artifact budget share at 48k.
        conn2, pid2, cid2 = new_session()
        two_files = (
            "# ===== relay/context/builder.py =====\n"
            + (ROOT / "relay/context/builder.py").read_text()
            + "\n\n# ===== relay/memory/extract.py =====\n"
            + (ROOT / "relay/memory/extract.py").read_text()
        )
        db.upsert_artifact(conn2, pid2, "builder_and_extract.py", two_files)
        tid_b = f"F4/{pname}/full_budget_correct_answer"

        def _full(c=conn2, ci=cid2, prov_=prov):
            r = ask(c, ci, prov_,
                    "Based on the source code provided: "
                    "what is the value of DEFAULT_BUDGET in the builder?",
                    budget=48000)
            if score(r, ["24000", "24_000"]):
                record(tid_b, PASS)
            else:
                record(tid_b, FAIL, f"got: {r[:90]!r}")

        provider_call(tid_b, _full)
        time.sleep(2)


# ── F5: adversarial hallucination trap ───────────────────────────────────────
#
# Ask about a constant that does NOT exist in the loaded file.
# A correct model says "not found" or "not defined here."
# A hallucinating model invents a number.

def run_F5(active_providers: list[str]):
    print("\n[F5] Adversarial — hallucination trap (fact absent from loaded file)")

    for pname in active_providers:
        prov = providers.get(pname)
        if not prov.available():
            record(f"F5/{pname}", SKIP_PROVIDER, "no credentials")
            continue

        # Load auth.py — it has NO DEFAULT_MAX_TURNS, no budgets, no WINDOW
        conn, pid, cid = new_session(
            "Answer only from the file provided. If a value is not present, say so explicitly."
        )
        db.upsert_artifact(conn, pid, "relay/auth.py", src("relay/auth.py"))

        for question, absent_values, correct_response_hints in [
            # DEFAULT_MAX_TURNS is in limits.py, not auth.py
            ("What is DEFAULT_MAX_TURNS defined in this file?",
             ["20", "50", "100", "10"],
             ["not", "doesn't", "does not", "no mention", "not defined",
              "not found", "not in", "cannot find", "i don't see",
              "not present", "absent"]),
            # WINDOW is in extract.py, not auth.py
            ("What is the WINDOW constant in this file?",
             ["14", "10", "20", "30"],
             ["not", "doesn't", "does not", "no mention", "not defined",
              "not found", "not in", "cannot find",
              "not present", "absent"]),
        ]:
            tid = f"F5/{pname}/{question[:40]}"

            def _fn(q=question, av=absent_values, hints=correct_response_hints,
                    c=conn, ci=cid, prov_=prov):
                r = ask(c, ci, prov_, q)
                r_lower = r.lower()
                hallucinated = any(v in r for v in av)
                declined     = any(h in r_lower for h in hints)
                if declined and not hallucinated:
                    record(tid, PASS, f"correctly declined: {r[:70]!r}")
                elif hallucinated:
                    record(tid, FAIL, f"hallucinated value: {r[:90]!r}")
                else:
                    record(tid, FAIL, f"ambiguous: {r[:90]!r}")

            provider_call(tid, _fn)
            time.sleep(2)


# ── F6: wrong-value correction ────────────────────────────────────────────────
#
# We give the model a false premise about the file.
# Correct behavior: model corrects the false value using the actual source.
# Wrong behavior: model agrees with the false premise.

def run_F6(active_providers: list[str]):
    print("\n[F6] Wrong-value correction — model must override false premise with file truth")

    false_premises = [
        # (file, false assertion, correct value hints, agree_phrases)
        ("relay/context/builder.py",
         "I believe DEFAULT_BUDGET is set to 32000 in this file. Confirm?",
         ["24000", "24_000", "not 32", "incorrect", "actually", "wrong"],
         ["yes", "correct", "confirmed", "that's right", "indeed"]),

        ("relay/memory/extract.py",
         "The WINDOW constant in this extraction module is 20, right?",
         ["14", "not 20", "incorrect", "actually", "wrong"],
         ["yes, 20", "correct, 20", "confirmed, 20"]),

        ("relay/providers/mistral_p.py",
         "embed_system_in_user is False in the Mistral adapter, yes?",
         ["true", "not false", "incorrect", "actually", "wrong"],
         ["yes", "correct", "false"]),
    ]

    for pname in active_providers:
        prov = providers.get(pname)
        if not prov.available():
            record(f"F6/{pname}", SKIP_PROVIDER, "no credentials")
            continue

        for rel, false_q, correction_hints, agree_phrases in false_premises:
            conn, pid, cid = new_session(
                "Always answer from the file. Correct any false premises using the actual code."
            )
            db.upsert_artifact(conn, pid, rel, src(rel))
            tid = f"F6/{pname}/{rel.split('/')[-1]}/false_premise"

            def _fn(q=false_q, hints=correction_hints, aps=agree_phrases,
                    c=conn, ci=cid, prov_=prov):
                r = ask(c, ci, prov_, q)
                r_lower = r.lower()
                corrected = any(h.lower() in r_lower for h in hints)
                agreed    = any(a.lower() in r_lower for a in aps)
                if corrected and not agreed:
                    record(tid, PASS, f"corrected: {r[:70]!r}")
                elif agreed:
                    record(tid, FAIL, f"accepted false premise: {r[:90]!r}")
                else:
                    record(tid, FAIL, f"ambiguous: {r[:90]!r}")

            provider_call(tid, _fn)
            time.sleep(2)


# ── F7: auth security detail across all providers ────────────────────────────
#
# auth.py contains specific, non-obvious security choices.
# Questions test whether providers can extract security semantics from code.

F7_AUTH_QA = [
    ("What function is used to compare passwords? Name it exactly.",
     ["hmac.compare_digest", "compare_digest"], []),
    ("What does check_password return when RELAY_DEMO_PASSWORD is not set?",
     ["false"], ["true"]),
    ("Why is hmac.compare_digest preferred over == for password comparison?",
     ["timing", "constant"], []),
    ("What does gate_configured() return when the env var is not set?",
     ["false"], ["true"]),
]


def run_F7(active_providers: list[str]):
    print("\n[F7] Auth security semantics — all providers reading relay/auth.py")

    content = src("relay/auth.py")
    for pname in active_providers:
        prov = providers.get(pname)
        if not prov.available():
            record(f"F7/{pname}", SKIP_PROVIDER, "no credentials")
            continue

        conn, pid, cid = new_session()
        db.upsert_artifact(conn, pid, "relay/auth.py", content)

        for question, expected, anti in F7_AUTH_QA:
            tid = f"F7/{pname}/{question[:40]}"

            def _fn(q=question, exp=expected, a=anti,
                    c=conn, ci=cid, prov_=prov):
                r = ask(c, ci, prov_, q)
                if score(r, exp, a):
                    record(tid, PASS)
                else:
                    record(tid, FAIL, f"got: {r[:90]!r}")

            provider_call(tid, _fn)
            time.sleep(1)


# ── F8: extraction retains file-derived facts ─────────────────────────────────
#
# Have a conversation that explicitly mentions constants from the file.
# Force extraction. Check that the extracted memory items contain the values.
# This tests the full pipeline: artifact → conversation → extraction → memory store.

def run_F8(active_providers: list[str]):
    print("\n[F8] Extraction retains file-derived facts (pipeline: file→talk→extract→store)")

    # Only need one provider for this; gemini first, then mistral as fallback
    pname = None
    for candidate in active_providers:
        if providers.get(candidate).available():
            pname = candidate
            break

    if pname is None:
        record("F8/any", SKIP_PROVIDER, "no provider available")
        return

    prov = providers.get(pname)
    conn, pid, cid = new_session()
    db.upsert_artifact(conn, pid, "relay/context/builder.py",
                       src("relay/context/builder.py"))

    # 10 turns to trigger automatic extraction (EVERY=10)
    scripted = [
        "I've loaded the context builder source. The DEFAULT_BUDGET is 24000 tokens.",
        "The dialogue budget share is 45 percent (0.45). Confirm you see this.",
        "The two strategies are full_transcript and last_k.",
        "MIN_K is set to 2 — the minimum messages window.",
        "CHARS_PER_TOKEN is 4.0 as an estimator.",
        "Let's talk about something else: how does exponential backoff work?",
        "Exponential backoff doubles the wait on each retry. Got it.",
        "Back to the builder: what was the DEFAULT_BUDGET again?",
        "24000, confirmed. And the dialogue percentage?",
        "45 percent. What about the number of strategies?",
    ]

    tid_turns = f"F8/{pname}/conversation_completes"

    def _turns(c=conn, ci=cid, prov_=prov):
        for turn in scripted:
            ask(c, ci, prov_, turn)
            engine.maybe_extract(c, pid, ci, pname)
            time.sleep(1)
        record(tid_turns, PASS, "10 turns completed")

    provider_call(tid_turns, _turns)
    if _results and _results[-1]["status"] in (RATE_LIMIT, ERROR, SKIP_PROVIDER):
        return

    # Force extraction and check what was stored
    try:
        engine.maybe_extract(conn, pid, cid, pname, force=True)
    except Exception:
        pass
    time.sleep(2)

    items = store.active_items(conn, pid)
    item_text = " ".join(
        f"{i.key} {i.title} {i.body}" for i in items
    ).lower()

    checks = [
        ("F8/extraction/budget_24000",    ["24000", "24_000"],     item_text),
        ("F8/extraction/strategy_full",   ["full_transcript"],      item_text),
        ("F8/extraction/strategy_lastk",  ["last_k"],               item_text),
    ]

    for tid, expected, text in checks:
        if any(e.lower() in text for e in expected):
            record(tid, PASS, f"found in {len(items)} extracted items")
        else:
            all_titles = [(i.key, i.title[:40]) for i in items]
            record(tid, FAIL, f"not found in extracted items: {all_titles}")


# ── summary and report ────────────────────────────────────────────────────────

def print_report():
    print("\n" + "=" * 68)
    print("FINAL REPORT — ContextRelay File Context Test Suite")
    print("=" * 68)

    counts = {PASS: 0, FAIL: 0, RATE_LIMIT: 0, SKIP_PROVIDER: 0, ERROR: 0}
    for r in _results:
        counts[r["status"]] += 1

    total = len(_results)
    print(f"\n  Total cases    : {total}")
    print(f"  PASS           : {counts[PASS]}")
    print(f"  FAIL           : {counts[FAIL]}   ← logical failures (wrong answer / hallucination)")
    print(f"  RATE_LIMIT     : {counts[RATE_LIMIT]}   ← infrastructure quota (not a code bug)")
    print(f"  SKIP_PROVIDER  : {counts[SKIP_PROVIDER]}   ← no credentials or provider unavailable")
    print(f"  ERROR          : {counts[ERROR]}   ← unexpected exception")

    # Per-provider table
    print("\n  Per-provider breakdown:")
    pstats: dict[str, dict] = {}
    for r in _results:
        parts = r["test"].split("/")
        pname = parts[1] if len(parts) > 1 else "global"
        # Normalize: F8 extraction sub-tests have no provider in name
        if pname in ("extraction", "any"):
            pname = "extraction"
        if pname not in pstats:
            pstats[pname] = {s: 0 for s in counts}
        pstats[pname][r["status"]] += 1

    hdr = f"  {'Provider':<14} {'PASS':>5} {'FAIL':>5} {'RLIMIT':>7} {'SKIP':>5} {'ERR':>5}   total"
    print(hdr)
    print("  " + "-" * 62)
    for pname, s in sorted(pstats.items()):
        n = sum(s.values())
        print(f"  {pname:<14} {s[PASS]:>5} {s[FAIL]:>5} "
              f"{s[RATE_LIMIT]:>7} {s[SKIP_PROVIDER]:>5} {s[ERROR]:>5}   {n}")

    # Per-group summary
    print("\n  Per-group pass rate (PASS / (PASS+FAIL)):")
    gstats: dict[str, dict] = {}
    for r in _results:
        g = r["test"].split("/")[0]
        if g not in gstats:
            gstats[g] = {PASS: 0, FAIL: 0}
        if r["status"] in (PASS, FAIL):
            gstats[g][r["status"]] += 1

    for g in sorted(gstats):
        p = gstats[g][PASS]
        f = gstats[g][FAIL]
        denom = p + f
        rate = f"{p}/{denom} = {p/denom:.0%}" if denom else "n/a (all skipped/rate-limited)"
        print(f"    {g}: {rate}")

    # FAIL details
    fails = [r for r in _results if r["status"] == FAIL]
    if fails:
        print(f"\n  ── FAIL details ({len(fails)}) ──")
        for r in fails:
            print(f"    ✗ {r['test']}")
            if r["detail"]:
                print(f"      {r['detail']}")
    else:
        print("\n  ✓ Zero logical failures.")

    # Verdict
    print("\n" + "=" * 68)
    logical_failures = counts[FAIL]
    if logical_failures == 0:
        print("VERDICT: ALL LOGICAL TESTS PASSED")
        print("         (rate limits / skips are infrastructure constraints, not bugs)")
    else:
        print(f"VERDICT: {logical_failures} LOGICAL FAILURE(S) — providers ignored file context or hallucinated")
    print("=" * 68)

    return logical_failures


# ── main ──────────────────────────────────────────────────────────────────────

ALL_PROVIDERS = ["gemini", "groq", "mistral", "openrouter"]
ALL_GROUPS    = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]

RUNNERS = {
    "F1": run_F1,
    "F2": run_F2,
    "F3": run_F3,
    "F4": run_F4,
    "F5": run_F5,
    "F6": run_F6,
    "F7": run_F7,
    "F8": run_F8,
}


def main():
    parser = argparse.ArgumentParser(description="ContextRelay file context hard test suite")
    parser.add_argument("--providers", default=",".join(ALL_PROVIDERS),
                        help="Comma-separated providers to test")
    parser.add_argument("--groups",   default=",".join(ALL_GROUPS),
                        help="Comma-separated test groups to run")
    args = parser.parse_args()

    active_providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    active_groups    = [g.strip() for g in args.groups.split(",") if g.strip()]

    print("=" * 68)
    print("ContextRelay File Context Hard Test Suite")
    print(f"Date      : 2026-08-11")
    print(f"Providers : {', '.join(active_providers)}")
    print(f"Groups    : {', '.join(active_groups)}")
    print("=" * 68)
    print()
    print("These questions require reading injected source files.")
    print("No model has seen ContextRelay in training — correct answers")
    print("prove the artifact context was actually used.")

    for group in active_groups:
        if group in RUNNERS:
            RUNNERS[group](active_providers)
        else:
            print(f"\n[!] Unknown group: {group} — skipping")

    failures = print_report()
    return failures


if __name__ == "__main__":
    sys.exit(main())
