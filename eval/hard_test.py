"""Hard verification harness for ContextRelay.

Run from the repo root:
    python eval/hard_test.py

Statuses
--------
PASS          - test passed
FAIL          - logical failure (wrong answer, assertion failed)
RATE_LIMIT    - provider returned 429 / quota-exhausted; unrelated tests continue
SKIP_PROVIDER - provider unavailable (no credentials)
ERROR         - unexpected exception unrelated to provider infra

Provider infra failures never terminate unrelated tests.
"""
from __future__ import annotations

import sys
import time
import traceback

sys.path.insert(0, ".")

from relay import db, engine, providers
from relay.providers import google_p, groq_p, mistral_p, openrouter_p
from relay.memory import store

# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

_results: list[tuple[str, str, str]] = []   # (name, status, detail)

PASS        = "PASS"
FAIL        = "FAIL"
RATE_LIMIT  = "RATE_LIMIT"
SKIP_PROVIDER = "SKIP_PROVIDER"
ERROR       = "ERROR"

_RATE_PHRASES = (
    "429",
    "ratelimit",
    "rate limit",
    "rate_limit",
    "quota",
    "too many requests",
    "free-models-per-day",
    "requests per minute",
    "requests per day",
    "capacity",
    "overloaded",
)


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(p in msg for p in _RATE_PHRASES)


def record(name: str, status: str, detail: str = "") -> None:
    marker = {PASS: "✓", FAIL: "✗", RATE_LIMIT: "⚡", SKIP_PROVIDER: "○", ERROR: "?"}
    sym = marker.get(status, "?")
    suffix = f"  ← {detail}" if detail else ""
    print(f"  {sym}  [{status:<14}]  {name}{suffix}")
    _results.append((name, status, detail))


def check(name: str, cond: bool, detail: str = "") -> None:
    record(name, PASS if cond else FAIL, "" if cond else detail)


def sep(title: str) -> None:
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fresh():
    conn = db.bootstrap(":memory:")
    p, c = db.get_or_create_default(conn)
    return conn, p, c


def go(conn, conv, provider, msg, budget=24000, k=20):
    r, pkt, _ = engine.run_turn(
        conn, conv, provider, msg,
        strategy="full_transcript", budget=budget, k=k,
    )
    return r, pkt


def xtr(conn, proj, conv, name):
    return engine.maybe_extract(conn, proj, conv, name, force=True)


def provider_call(test_name: str, fn):
    """
    Execute fn(); return its return value on success.
    On ProviderError that looks like a rate-limit, record RATE_LIMIT and return None.
    On other ProviderError, record FAIL and return None.
    On any other exception, record ERROR and return None.
    Caller receives None to signal "skip the rest of this test".
    """
    try:
        return fn()
    except providers.ProviderError as e:
        if _is_rate_limit(e):
            record(test_name, RATE_LIMIT, str(e)[:120])
        else:
            record(test_name, FAIL, str(e)[:120])
        return None
    except Exception as e:
        tb = traceback.format_exc().strip().splitlines()[-1]
        record(test_name, ERROR, tb[:120])
        return None


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

def _build_pmap():
    pmap = {}
    candidates = {
        "gemini":      google_p.GoogleProvider,
        "groq":        groq_p.GroqProvider,
        "mistral":     mistral_p.MistralProvider,
        "openrouter":  openrouter_p.OpenRouterProvider,
    }
    for name, cls in candidates.items():
        try:
            p = cls()
            if p.available():
                pmap[name] = p
            else:
                print(f"  ○  [{SKIP_PROVIDER:<14}]  {name}  ← no credentials")
        except Exception as e:
            print(f"  ?  [{ERROR:<14}]  {name}  ← {e}")
    return pmap


# ---------------------------------------------------------------------------
# T1 — Chat: all providers reply
# ---------------------------------------------------------------------------

def run_t1(pmap):
    sep("T1 — Chat: all 4 providers reply")
    for name, p in pmap.items():
        conn, proj, conv = fresh()
        result = provider_call(
            f"T1/{name}/chat",
            lambda p=p, conn=conn, conv=conv: go(conn, conv, p, "Say exactly: HELLO"),
        )
        if result is None:
            continue
        reply, pkt = result
        check(f"T1/{name}/replies",   bool(reply))
        check(f"T1/{name}/tokens>0",  pkt.token_count > 0)


# ---------------------------------------------------------------------------
# T2 — Extraction: all providers produce keys
# ---------------------------------------------------------------------------

def run_t2(pmap):
    sep("T2 — Extraction: all 4 providers produce keys")
    for name, p in pmap.items():
        conn, proj, conv = fresh()

        ok = True
        for msg in [
            "Our project is called ArcticDB.",
            "Primary datastore: PostgreSQL. API layer: FastAPI.",
            "We deploy on AWS ECS using Fargate.",
        ]:
            r = provider_call(f"T2/{name}/setup", lambda p=p, conn=conn, conv=conv, m=msg: go(conn, conv, p, m))
            if r is None:
                ok = False
                break

        if not ok:
            continue

        ext = provider_call(f"T2/{name}/extract", lambda conn=conn, proj=proj, conv=conv, n=name: xtr(conn, proj, conv, n))
        if ext is None:
            continue
        keys = [it.key for it in ext.items] if ext else []
        check(f"T2/{name}/items≥2",      len(keys) >= 2,  f"got {keys}")
        check(f"T2/{name}/has_datastore", any("datastore" in k for k in keys), f"{keys}")


# ---------------------------------------------------------------------------
# T3 — Supersession: 3 overwrites of same key
# ---------------------------------------------------------------------------

def run_t3(pmap):
    sep("T3 — Supersession: 3 overwrites of same key")
    if "gemini" not in pmap:
        record("T3", SKIP_PROVIDER, "gemini unavailable")
        return
    p = pmap["gemini"]

    try:
        conn, proj, conv = fresh()
        go(conn, conv, p, "Primary datastore is PostgreSQL.")
        xtr(conn, proj, conv, "gemini")
        go(conn, conv, p, "Switching primary datastore to MongoDB.")
        xtr(conn, proj, conv, "gemini")
        go(conn, conv, p, "Actually switching primary datastore to CockroachDB.")
        xtr(conn, proj, conv, "gemini")

        active = store.active_items(conn, proj)
        pairs  = store.superseded_pairs(conn, proj)
        ds = [i for i in active if "datastore" in i.key]
        check("T3/one_active_datastore", len(ds) == 1,  str([i.title for i in ds]))
        check("T3/superseded_pairs≥2",  len(pairs) >= 2)
        check("T3/final_is_cockroach",  bool(ds) and "cockroach" in ds[0].title.lower(),
              ds[0].title if ds else "no ds item")
    except providers.ProviderError as e:
        if _is_rate_limit(e):
            record("T3", RATE_LIMIT, str(e)[:120])
        else:
            record("T3", FAIL, str(e)[:120])
    except Exception:
        record("T3", ERROR, traceback.format_exc().strip().splitlines()[-1][:120])


# ---------------------------------------------------------------------------
# T4 — Cross-provider 12-combo matrix
# ---------------------------------------------------------------------------

def run_t4(pmap):
    sep("T4 — Cross-provider 12-combo matrix")
    MSGS = [
        "Project: NexusPay.",
        "Primary datastore: PostgreSQL. Then switched to MongoDB.",
        "API: FastAPI. Auth: JWT.",
        "Deploy on Kubernetes via Helm.",
    ]
    Q = "Current DB and what it replaced? API and auth? Deployment?"

    for nameA, pA in pmap.items():
        conn, proj, conv = fresh()

        # Build context with provider A
        build_ok = True
        for m in MSGS:
            r = provider_call(
                f"T4/{nameA}→*/setup",
                lambda pA=pA, conn=conn, conv=conv, m=m: go(conn, conv, pA, m),
            )
            if r is None:
                build_ok = False
                break
        if not build_ok:
            # Record rate-limit for all B combos from this A
            for nameB in pmap:
                if nameB != nameA:
                    record(f"T4/{nameA}→{nameB}", RATE_LIMIT, f"{nameA} failed during setup")
            continue

        ext = provider_call(
            f"T4/{nameA}→*/extract",
            lambda conn=conn, proj=proj, conv=conv, n=nameA: xtr(conn, proj, conv, n),
        )
        if ext is None:
            for nameB in pmap:
                if nameB != nameA:
                    record(f"T4/{nameA}→{nameB}", RATE_LIMIT, f"{nameA} extraction failed")
            continue

        for nameB, pB in pmap.items():
            if nameA == nameB:
                continue
            result = provider_call(
                f"T4/{nameA}→{nameB}",
                lambda pB=pB, conn=conn, conv=conv: go(conn, conv, pB, Q),
            )
            if result is None:
                continue
            reply, _ = result
            rl = reply.lower()
            score = sum([
                "mongo"      in rl,
                "postgres"   in rl,
                "fastapi"    in rl,
                ("jwt" in rl or "oauth" in rl),
                ("kubernetes" in rl or "helm" in rl),
            ])
            check(f"T4/{nameA}→{nameB}/≥3of5", score >= 3, f"{score}/5")


# ---------------------------------------------------------------------------
# T5 — Adversarial: contradictory decisions in one message
# ---------------------------------------------------------------------------

def run_t5(pmap):
    sep("T5 — Adversarial: contradictory decisions in one message")
    p_name = next((n for n in ("gemini", "groq", "mistral", "openrouter") if n in pmap), None)
    if p_name is None:
        record("T5", SKIP_PROVIDER, "no providers available")
        return
    p = pmap[p_name]

    try:
        conn, proj, conv = fresh()
        go(conn, conv, p, "Use PostgreSQL. Actually MongoDB. Final answer: Redis as primary.")
        xtr(conn, proj, conv, p_name)
        active = store.active_items(conn, proj)
        ds = [i for i in active if any(x in i.key for x in
              ["datastore", "database", "store", "cache"])]
        check("T5/extracts_something",   len(active) > 0,  str([i.title for i in active]))
        check("T5/unique_datastore_key", len(ds) <= 1,     str([i.title for i in ds]))
    except providers.ProviderError as e:
        status = RATE_LIMIT if _is_rate_limit(e) else FAIL
        record("T5", status, str(e)[:120])
    except Exception:
        record("T5", ERROR, traceback.format_exc().strip().splitlines()[-1][:120])


# ---------------------------------------------------------------------------
# T6 — 8 decisions → extract → provider B recalls ≥5
# ---------------------------------------------------------------------------

def run_t6(pmap):
    sep("T6 — 8 decisions → extract → provider B recalls ≥5")
    pA_name = next((n for n in ("openrouter", "groq", "gemini", "mistral") if n in pmap), None)
    pB_name = next((n for n in ("mistral", "gemini", "groq", "openrouter")
                    if n in pmap and n != pA_name), None)
    if not pA_name or not pB_name:
        record("T6", SKIP_PROVIDER, f"need 2 providers, have {list(pmap)}")
        return

    pA, pB = pmap[pA_name], pmap[pB_name]
    DECISIONS = [
        "Primary datastore is PostgreSQL.",
        "Caching layer is Redis.",
        "API framework is FastAPI.",
        "Auth uses JWT.",
        "Deploying on AWS ECS Fargate.",
        "Message queue is RabbitMQ.",
        "Monitoring via Prometheus.",
        "CI/CD is GitHub Actions.",
    ]

    try:
        conn, proj, conv = fresh()
        for msg in DECISIONS:
            result = provider_call(
                f"T6/{pA_name}/setup",
                lambda pA=pA, conn=conn, conv=conv, m=msg: go(conn, conv, pA, m),
            )
            if result is None:
                return

        ext = provider_call(
            f"T6/{pA_name}/extract",
            lambda conn=conn, proj=proj, conv=conv, n=pA_name: xtr(conn, proj, conv, n),
        )
        if ext is None:
            return
        keys = [it.key for it in ext.items] if ext else []
        check("T6/extracted≥5", len(keys) >= 5, f"{len(keys)}: {keys}")

        result = provider_call(
            f"T6/{pB_name}/recall",
            lambda pB=pB, conn=conn, conv=conv: go(
                conn, conv, pB, "List every technology decision we've made."
            ),
        )
        if result is None:
            return
        reply, _ = result
        rl = reply.lower()
        hits = sum(1 for w in [
            "postgres", "redis", "fastapi", "jwt",
            "fargate", "rabbitmq", "prometheus", "github",
        ] if w in rl)
        check(f"T6/{pB_name}/recalls≥5", hits >= 5, f"hits={hits}")
    except providers.ProviderError as e:
        status = RATE_LIMIT if _is_rate_limit(e) else FAIL
        record("T6", status, str(e)[:120])
    except Exception:
        record("T6", ERROR, traceback.format_exc().strip().splitlines()[-1][:120])


# ---------------------------------------------------------------------------
# T7 — Three-way A→B→C chain
# ---------------------------------------------------------------------------

def run_t7(pmap):
    sep("T7 — Three-way A→B→C chain (openrouter→groq→mistral)")
    # Pick three distinct providers, preference for the named trio
    preferred = [("openrouter", "groq", "mistral"),
                 ("gemini", "groq", "mistral"),
                 ("gemini", "mistral", "groq"),
                 ("groq", "mistral", "gemini")]
    trio = next(
        ((a, b, c) for a, b, c in preferred
         if a in pmap and b in pmap and c in pmap),
        None,
    )
    if trio is None:
        record("T7", SKIP_PROVIDER, f"need 3 distinct providers, have {list(pmap)}")
        return

    pA_n, pB_n, pC_n = trio
    pA, pB, pC = pmap[pA_n], pmap[pB_n], pmap[pC_n]

    try:
        conn, proj, conv = fresh()

        for step in [
            (pA, pA_n, "Project: Helios. Primary DB: PostgreSQL."),
            (pA, pA_n, "Switching primary DB to TimescaleDB for time-series."),
        ]:
            p, n, m = step
            r = provider_call(f"T7/{n}/setup", lambda p=p, conn=conn, conv=conv, m=m: go(conn, conv, p, m))
            if r is None:
                return
        ext = provider_call(f"T7/{pA_n}/extract", lambda conn=conn, proj=proj, conv=conv, n=pA_n: xtr(conn, proj, conv, n))
        if ext is None:
            return

        r = provider_call(f"T7/{pB_n}/setup", lambda pB=pB, conn=conn, conv=conv: go(conn, conv, pB, "API framework: GraphQL with Strawberry."))
        if r is None:
            return
        ext = provider_call(f"T7/{pB_n}/extract", lambda conn=conn, proj=proj, conv=conv, n=pB_n: xtr(conn, proj, conv, n))
        if ext is None:
            return

        result = provider_call(
            f"T7/{pC_n}/recall",
            lambda pC=pC, conn=conn, conv=conv: go(
                conn, conv, pC,
                "What database are we using and why? What API framework?"
            ),
        )
        if result is None:
            return
        reply, _ = result
        rl = reply.lower()
        check(f"T7/{pC_n}/knows_timescale", "timescale" in rl, reply[:120])
        check(f"T7/{pC_n}/knows_graphql",   "graphql"   in rl, reply[:120])
    except providers.ProviderError as e:
        status = RATE_LIMIT if _is_rate_limit(e) else FAIL
        record("T7", status, str(e)[:120])
    except Exception:
        record("T7", ERROR, traceback.format_exc().strip().splitlines()[-1][:120])


# ---------------------------------------------------------------------------
# T8 — Session isolation
# ---------------------------------------------------------------------------

def run_t8(pmap):
    sep("T8 — Session isolation (two sessions, no bleed)")
    # Prefer gemini (reliable, no daily cap issues); fall back gracefully
    p_name = next((n for n in ("gemini", "groq", "mistral") if n in pmap), None)
    if p_name is None:
        record("T8", SKIP_PROVIDER, f"need at least one stable provider, have {list(pmap)}")
        return
    p = pmap[p_name]

    try:
        connA, projA, convA = fresh()
        connB, projB, convB = fresh()

        r = provider_call("T8/A/setup",  lambda: go(connA, convA, p, "Our project code is ALPHA-7."))
        if r is None: return
        provider_call("T8/A/extract", lambda: xtr(connA, projA, convA, p_name))

        time.sleep(4)

        r = provider_call("T8/B/setup",  lambda: go(connB, convB, p, "Our project code is BETA-9."))
        if r is None: return
        provider_call("T8/B/extract", lambda: xtr(connB, projB, convB, p_name))

        time.sleep(4)

        rA_result = provider_call("T8/A/recall", lambda: go(connA, convA, p, "What is our project code?"))
        if rA_result is None: return
        rA, _ = rA_result

        time.sleep(4)

        rB_result = provider_call("T8/B/recall", lambda: go(connB, convB, p, "What is our project code?"))
        if rB_result is None: return
        rB, _ = rB_result

        check("T8/A_knows_ALPHA",    "alpha" in rA.lower(), rA[:80])
        check("T8/A_no_BETA_bleed",  "beta"  not in rA.lower(), rA[:80])
        check("T8/B_knows_BETA",     "beta"  in rB.lower(), rB[:80])
        check("T8/B_no_ALPHA_bleed", "alpha" not in rB.lower(), rB[:80])
    except providers.ProviderError as e:
        status = RATE_LIMIT if _is_rate_limit(e) else FAIL
        record("T8", status, str(e)[:120])
    except Exception:
        record("T8", ERROR, traceback.format_exc().strip().splitlines()[-1][:120])


# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------

def _report():
    print(f"\n{'═' * 62}")
    print("  FINAL REPORT")
    print(f"{'═' * 62}")

    by_test: dict[str, list[tuple[str, str]]] = {}
    for name, status, detail in _results:
        prefix = name.split("/")[0]
        by_test.setdefault(prefix, []).append((name, status))

    all_statuses = []
    for t in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]:
        cases = by_test.get(t, [])
        if not cases:
            print(f"  {t}: (did not run)")
            continue
        counts: dict[str, int] = {}
        for _, s in cases:
            counts[s] = counts.get(s, 0) + 1
        all_statuses.extend(s for _, s in cases)
        parts = []
        if counts.get(PASS):        parts.append(f"{counts[PASS]} PASS")
        if counts.get(FAIL):        parts.append(f"{counts[FAIL]} FAIL")
        if counts.get(RATE_LIMIT):  parts.append(f"{counts[RATE_LIMIT]} RATE_LIMIT")
        if counts.get(SKIP_PROVIDER): parts.append(f"{counts[SKIP_PROVIDER]} SKIP_PROVIDER")
        if counts.get(ERROR):       parts.append(f"{counts[ERROR]} ERROR")
        print(f"  {t}: {', '.join(parts)}")

    total = len(all_statuses)
    n_pass  = all_statuses.count(PASS)
    n_fail  = all_statuses.count(FAIL)
    n_rl    = all_statuses.count(RATE_LIMIT)
    n_skip  = all_statuses.count(SKIP_PROVIDER)
    n_err   = all_statuses.count(ERROR)
    print(f"\n  Total: {total}  |  {n_pass} PASS  {n_fail} FAIL  "
          f"{n_rl} RATE_LIMIT  {n_skip} SKIP_PROVIDER  {n_err} ERROR")

    logical_failures = n_fail + n_err
    if logical_failures:
        print(f"\n  LOGICAL FAILURES ({logical_failures}):")
        for name, status, detail in _results:
            if status in (FAIL, ERROR):
                print(f"    {name}: {detail}")
    print(f"{'═' * 62}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    # Load .env if present (local runs)
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    os.environ.setdefault(k.strip(), v.strip())

    print("Building provider map...")
    pmap = _build_pmap()
    print(f"Available: {list(pmap)}\n")

    run_t1(pmap)
    run_t2(pmap)
    run_t3(pmap)
    run_t4(pmap)
    run_t5(pmap)
    run_t6(pmap)
    run_t7(pmap)
    run_t8(pmap)

    _report()
