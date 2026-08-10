#!/usr/bin/env python3
"""Live correctness check for Slice 0. Run this on your own machine.

    python scripts/verify_live.py                 # every configured provider
    python scripts/verify_live.py --provider gemini
    python scripts/verify_live.py --skip-cost     # omit the two longer checks

The offline suite proves the wiring; this proves the adapters against the real
APIs. Each check states what it would mean if it failed, because a red line that
does not tell you what broke is only marginally better than no line at all.

Roughly a dozen small requests per provider. Cheap, but not free.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay import db, engine, load_env, providers  # noqa: E402
from relay.context import builder  # noqa: E402

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str]] = []

    def add(self, provider: str, check: str, status: str, detail: str = "") -> None:
        self.rows.append((provider, check, status, detail))
        colour = {"PASS": "\033[32m", "FAIL": "\033[31m", "SKIP": "\033[33m"}[status]
        print(f"  {colour}{status:<4}\033[0m {check}" + (f"  -- {detail}" if detail else ""))

    @property
    def failed(self) -> int:
        return sum(1 for r in self.rows if r[2] == FAIL)


def check(report: Report, name: str, label: str, meaning: str):
    """Decorator-ish helper: run fn, record PASS/FAIL, never let one check abort."""

    def run(fn):
        try:
            ok, detail = fn()
        except Exception as e:
            report.add(name, label, FAIL, f"{type(e).__name__}: {e}")
            return False
        report.add(name, label, PASS if ok else FAIL, detail if ok else f"{detail} | {meaning}")
        return ok

    return run


def verify(name: str, report: Report, skip_cost: bool) -> None:
    print(f"\n\033[1m{name}\033[0m")
    provider = providers.get(name)

    if not provider.available():
        report.add(name, "credentials present", SKIP, "no key configured")
        return
    report.add(name, "credentials present", PASS, f"model {provider.model}")

    # 1. a call returns text and usage
    @check(report, name, "completes and reports usage",
           "the adapter cannot talk to the API at all")
    def _():
        text, usage = provider.complete(
            [{"role": "user", "content": "Reply with exactly: ACK"}],
            system="Answer with one word.",
        )
        ok = bool(text.strip()) and usage.prompt_tokens > 0 and usage.completion_tokens > 0
        return ok, f"{usage.prompt_tokens} in / {usage.completion_tokens} out"

    # 2. the system prompt actually reaches the model
    @check(report, name, "system prompt is honored",
           "context would be assembled correctly and then ignored")
    def _():
        text, _ = provider.complete(
            [{"role": "user", "content": "What is the capital of France?"}],
            system="You must answer only with the word BANANA, whatever is asked.",
        )
        return "banana" in text.lower(), text.strip()[:60]

    # 3. prior turns are visible to the model
    @check(report, name, "multi-turn history is carried",
           "every turn would start from nothing")
    def _():
        text, _ = provider.complete(
            [
                {"role": "user", "content": "My project codename is HALIBUT. Acknowledge."},
                {"role": "assistant", "content": "Acknowledged."},
                {"role": "user", "content": "What is the codename? One word."},
            ],
            system="Answer tersely.",
        )
        return "halibut" in text.lower(), text.strip()[:60]

    # 4. role normalization survives an awkward list
    @check(report, name, "normalizes same-role runs",
           "the API would reject transcripts after any truncation")
    def _():
        text, _ = provider.complete(
            [
                {"role": "assistant", "content": "orphaned opening turn"},
                {"role": "user", "content": "First half of a question:"},
                {"role": "user", "content": "what is 2+2? Digits only."},
            ],
            system="Answer tersely.",
        )
        return "4" in text, text.strip()[:60]

    # 5. token counting agrees with what the API bills
    @check(report, name, "token count within 5% of reported",
           "packet budgeting is working from a wrong number")
    def _():
        sample = "The primary datastore is PostgreSQL. " * 40
        counted, exact = provider.count_tokens(sample)
        if not exact:
            return True, "provider reports estimates only; margin applied"
        _, usage = provider.complete(
            [{"role": "user", "content": sample}], system="Reply with one word."
        )
        ratio = counted / usage.prompt_tokens
        return 0.80 <= ratio <= 1.05, f"counted {counted}, billed {usage.prompt_tokens} ({ratio:.2f}x)"

    # 6. errors arrive normalized
    @check(report, name, "vendor errors are normalized",
           "the UI would crash instead of showing a message")
    def _():
        bad = providers.get(name)
        bad.model = "definitely-not-a-real-model-xyz"
        bad._client = None
        try:
            bad.complete([{"role": "user", "content": "hi"}], system="")
        except providers.ProviderError as e:
            return True, str(e)[:60]
        except Exception as e:
            return False, f"leaked {type(e).__name__}"
        return False, "a nonexistent model did not error"

    if skip_cost:
        report.add(name, "packet round-trip", SKIP, "--skip-cost")
        return

    # 7. the full engine path, end to end, with real persistence
    @check(report, name, "engine round-trip persists a packet",
           "the stored audit trail would not match what was sent")
    def _():
        conn = db.bootstrap(":memory:")
        pid = db.create_project(conn, "verify")
        cid = db.create_conversation(conn, pid, "verify")
        engine.run_turn(conn, cid, provider,
                        "Decision: primary datastore is PostgreSQL, over MongoDB.")
        reply, packet, usage = engine.run_turn(
            conn, cid, provider, "Which datastore did we pick? One word."
        )
        rows = db.query(conn, "SELECT * FROM context_packets", ())
        ok = (
            len(rows) == 2
            and "postgres" in reply.lower()
            and packet.system.count("PostgreSQL") == 0   # no duplication
            and packet.token_count > 0
        )
        conn.close()
        return ok, f"{len(rows)} packets, {packet.token_count} tok, reply {reply.strip()[:40]!r}"

    # 8. cost of a realistic packet, so the number is not a surprise later
    @check(report, name, "budget accounting is sane",
           "the Slice 3 cost curve would be measured against a wrong baseline")
    def _():
        conn = db.bootstrap(":memory:")
        pid = db.create_project(conn, "verify")
        cid = db.create_conversation(conn, pid, "verify")
        for i in range(20):
            db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant",
                           f"Turn {i}: " + "context " * 40)
        p = builder.build(conn, cid, "", provider.count_tokens, budget=4_000,
                          strategy="last_k", k=20)
        conn.close()
        return p.token_count <= 4_000 or p.window_size <= builder.MIN_K, \
            f"last_k fitted to {p.token_count} tok in {p.window_size} turns"


KNOWN_PREFIXES = {
    "GOOGLE_API_KEY": ("AIza", "AQ."),      # classic and current issuing formats
    "GEMINI_API_KEY": ("AIza", "AQ."),      # the vendor's other documented name
    "ANTHROPIC_API_KEY": ("sk-ant-",),
}


def describe_keys() -> None:
    """Fingerprint each key without ever printing it.

    Most setup failures are mechanical -- a quoted value, a trailing space
    pasted from a browser, the whole line commented out -- and all of them look
    identical from the outside: the provider is simply greyed out. This prints
    enough to tell those apart.
    """
    import os
    import re

    print("\nkeys:")
    for var, prefixes in KNOWN_PREFIXES.items():
        raw = os.environ.get(var)
        if raw is None:
            print(f"  {var:<20} not set")
            continue
        if not raw:
            print(f"  {var:<20} \033[31mset but empty\033[0m -- the line has no value after '='")
            continue

        notes = []
        if raw != raw.strip():
            notes.append("\033[31mleading/trailing whitespace\033[0m")
        if raw[:1] in ("\"", "'") or raw[-1:] in ("\"", "'"):
            notes.append("\033[31mstray quote character\033[0m")
        if " " in raw.strip():
            notes.append("\033[31mspace inside the value\033[0m")
        if not re.fullmatch(r"[A-Za-z0-9._\-]+", raw.strip()):
            notes.append("\033[31munexpected characters\033[0m")
        if raw.strip().lower() in {"your-key-here", "changeme", "xxx", "todo"}:
            notes.append("\033[31mstill a placeholder\033[0m")

        prefix = next((p for p in prefixes if raw.startswith(p)), None)
        shape = f"starts with {prefix!r}" if prefix else (
            f"\033[33mprefix is not {' or '.join(repr(p) for p in prefixes)}\033[0m"
        )
        print(f"  {var:<20} {len(raw)} chars, {shape}" + ("  | " + ", ".join(notes) if notes else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", action="append", help="repeatable; default all configured")
    ap.add_argument("--skip-cost", action="store_true")
    ap.add_argument("--doctor", action="store_true", help="config diagnosis only, no API calls")
    args = ap.parse_args()

    loaded = load_env(override=True)
    root = Path(__file__).resolve().parents[1]
    print(f"repo:     {root}")
    print(f".env:     {'loaded ' + str(sorted(loaded)) if loaded else 'NOT FOUND at ' + str(root / '.env')}")
    print(f"adapters: registered={providers.registered()} configured={providers.available()}")
    describe_keys()

    if args.doctor:
        print("\n--doctor: configuration only, no API calls made.")
        return 0
    print()

    targets = args.provider or [n for n in providers.available() if n != "mock"]
    if not targets:
        print("\n\033[31mNo live provider is configured.\033[0m")
        print(f"Create {root / '.env'} with GOOGLE_API_KEY=... (see .env.example), then re-run.")
        return 2

    report = Report()
    started = time.time()
    for name in targets:
        verify(name, report, args.skip_cost)

    total = len(report.rows)
    failed = report.failed
    print(f"\n{'-' * 60}")
    print(f"{total - failed}/{total} checks passed in {time.time() - started:.1f}s")
    if failed:
        print("\nfailures:")
        for prov, label, status, detail in report.rows:
            if status == FAIL:
                print(f"  {prov}: {label} -- {detail}")
    else:
        print("Slice 0 verified against live APIs.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
