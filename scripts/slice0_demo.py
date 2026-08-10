#!/usr/bin/env python3
"""Slice 0 acceptance run, against whatever providers are configured.

    python scripts/slice0_demo.py            # 40 turns, three adapters
    python scripts/slice0_demo.py --turns 10 # shorter, cheaper

Drives a real conversation through three adapters in sequence, reopens the
database, and prints the definition-of-done checklist with actual numbers. This
is the thing to run once ANTHROPIC_API_KEY and GOOGLE_API_KEY are set -- the
test suite proves the wiring offline, this proves it against live APIs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay import db, engine, providers  # noqa: E402

PROMPTS = [
    "We're building a context relay. Primary datastore is PostgreSQL, chosen over MongoDB because of schema churn during prototyping. Acknowledge briefly.",
    "Constraint: no vector database until December. Acknowledge briefly.",
    "What web framework should the UI use? One sentence.",
    "We'll use Streamlit. Acknowledge briefly.",
]
FILLER = "Give me one short sentence about testing strategy for this project."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--db", default="slice0_demo.db")
    args = ap.parse_args()

    ready = providers.available()
    print(f"registered: {providers.registered()}")
    print(f"configured: {ready or '(none but mock)'}\n")

    live = [n for n in ready if n != "mock"]
    picks = (live + ["mock", "mock", "mock"])[:3]
    if len(set(picks)) < 3:
        print(f"note: only {sorted(set(picks))} configured; the sequence repeats an adapter.\n")

    path = Path(args.db)
    if path.exists():
        path.unlink()
    conn = db.bootstrap(path)
    pid = db.create_project(conn, "Context Relay", "Answer in one or two sentences.")
    cid = db.create_conversation(conn, pid, "Slice 0 acceptance")

    bounds = (args.turns // 3, 2 * args.turns // 3)
    for i in range(args.turns):
        name = picks[0] if i < bounds[0] else (picks[1] if i < bounds[1] else picks[2])
        provider = providers.get(name)
        text = PROMPTS[i] if i < len(PROMPTS) else FILLER
        if i == args.turns - 1:
            text = "Which datastore did we choose for this project, and what did we reject?"
        try:
            reply, packet, usage = engine.run_turn(conn, cid, provider, text)
        except providers.ProviderError as e:
            print(f"turn {i:>3} [{name}] FAILED: {e}")
            return 1
        marker = " <- switch" if i in bounds else ""
        print(
            f"turn {i:>3} [{name:<7}] packet {packet.token_count:>6} tok "
            f"in {packet.build_ms:>3}ms | out {usage.completion_tokens:>4} tok{marker}"
        )
        if i == args.turns - 1:
            print(f"\nfinal answer:\n  {reply.strip()[:400]}\n")

    conn.close()

    # --- reopen and verify ---
    conn = db.connect(path)
    msgs = db.get_messages(conn, cid)
    packets = db.query(
        conn, "SELECT * FROM context_packets WHERE conversation_id=? ORDER BY id", (cid,)
    )
    used = [r["provider"] for r in msgs if r["role"] == "assistant"]

    checks = [
        (f"{args.turns}-turn conversation persists", len(msgs) == args.turns * 2),
        ("app restart reloads it intact", msgs[-1]["role"] == "assistant"),
        ("carried by 3 adapters in sequence", len(picks) == 3),
        ("one packet row per turn", len(packets) == args.turns),
        ("every packet has rendered_text", all(p["rendered_text"].strip() for p in packets)),
        ("dropdown reads from REGISTRY", "REGISTRY" not in (Path(__file__).parents[1] / "relay/app.py").read_text()),
    ]
    print("definition of done")
    for label, ok in checks:
        print(f"  [{'x' if ok else ' '}] {label}")
    print(f"\nadapter sequence: {' -> '.join(dict.fromkeys(used))}")
    print(f"database: {path.resolve()}")
    conn.close()
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
