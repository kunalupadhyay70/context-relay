#!/usr/bin/env python3
"""Record golden extraction fixtures from a REAL model. Makes live API calls.

    python scripts/record_extractions.py --dry-run   # show the plan, call nothing
    python scripts/record_extractions.py             # record, refusing to overwrite
    python scripts/record_extractions.py --refresh   # overwrite existing fixtures

Never invoked by pytest. `tests/test_extract_golden.py` replays what this writes
and never contacts a model itself.

Output goes through the production parser and validator. A fixture that had to
bypass those to be written would be a fixture of something the running system
would reject, which is worse than having none.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from relay import db, load_env, providers  # noqa: E402
from relay.memory import extract, store  # noqa: E402

CONVERSATIONS = ROOT / "eval" / "golden" / "conversations.yaml"
FIXTURES = ROOT / "tests" / "fixtures" / "golden"


def diagnose(error: str, model: str) -> str:
    """Say which layer failed. "Fix the model or the prompt" is wrong advice
    when a proxy refused the connection and the request never reached Google."""
    low = error.lower()
    if "proxy" in low or "not allowed by rule" in low or "name resolution" in low:
        return (
            "This is a network/proxy refusal -- the request never reached the API, "
            "so the key and the model were never evaluated. Check egress to "
            "generativelanguage.googleapis.com."
        )
    if "quota" in low or "429" in low or "resource_exhausted" in low:
        return (
            f"Quota or rate limit on {model}. Either wait, or set "
            "RELAY_EXTRACT_MODEL to a model your key can serve."
        )
    if "404" in low or "not_found" in low:
        return (
            f"{model} was not found for this key. Set RELAY_EXTRACT_MODEL to a "
            "model you can actually call."
        )
    if "401" in low or "403" in low or "permission" in low or "api key" in low:
        return (
            f"The API rejected the credential for {model}. Run "
            "`python scripts/verify_live.py --doctor` to check what is configured."
        )
    return "Unrecognised failure. The raw response is above."


def pick_provider() -> tuple[str, object]:
    """The configured extraction provider, or a clear refusal.

    Never silently falls back to another provider or model. A fixture recorded
    against something other than what you configured would be measuring the
    wrong thing while looking fine.
    """
    live = [n for n in providers.available() if n != "mock"]
    if not live:
        raise SystemExit(
            "No live provider is configured.\n"
            f"  .env expected at: {ROOT / '.env'}\n"
            "  Run `python scripts/verify_live.py --doctor` to see what is set."
        )
    if len(live) > 1:
        raise SystemExit(
            f"More than one live provider configured ({live}). "
            "Pass --provider to choose which records the fixtures."
        )
    name = live[0]
    return name, extract.extraction_provider(providers, name)


def build_conversation(conn, spec: dict) -> tuple[int, int]:
    project_id = db.create_project(conn, spec["id"], "")
    cid = db.create_conversation(conn, project_id, spec["title"])
    for role, content in spec["messages"]:
        db.add_message(conn, cid, role, content)
    return project_id, cid


def record_one(conn, spec: dict, provider, provider_name: str) -> dict:
    """Replay a conversation, extracting at the declared points."""
    project_id, cid = build_conversation(conn, spec)
    all_messages = db.get_messages(conn, cid)
    passes = []

    for cut in spec["extract_after"]:
        # Rebuild the conversation up to `cut` so the extraction window matches
        # what the running system would have seen at that moment.
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND id > ?",
            (cid, all_messages[cut - 1]["id"]),
        )
        conn.commit()

        active_before = [
            {"type": i.type, "key": i.key, "title": i.title, "body": i.body}
            for i in store.active_items(conn, project_id)
        ]
        result = extract.extract(conn, project_id, cid, provider)

        passes.append({
            "after_message": cut,
            "active_before": active_before,
            "raw_response": result.raw,
            "items": [
                {
                    "type": i.type, "key": i.key, "title": i.title, "body": i.body,
                    "rejected_alternatives": i.rejected_alternatives,
                    "importance": i.importance,
                }
                for i in result.items
            ],
            "resolves": result.resolves,
            "applied": result.applied,
            "reused_keys": result.reused_keys,
            "new_keys": result.new_keys,
        })

        # Restore the full transcript for the next cut.
        for row in all_messages:
            if row["id"] > all_messages[cut - 1]["id"]:
                db.execute(
                    conn,
                    """INSERT INTO messages (id, conversation_id, role, content,
                       provider, model, token_count, created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (row["id"], row["conversation_id"], row["role"], row["content"],
                     row["provider"], row["model"], row["token_count"], row["created_at"]),
                )

    return {
        "fixture_id": spec["id"],
        "title": spec["title"],
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provider": provider_name,
        "model": provider.model,          # the model, never the key
        "extract_window": extract.WINDOW,
        "passes": passes,
        "final_active": [
            {"type": i.type, "key": i.key, "title": i.title, "body": i.body,
             "rejected_alternatives": i.rejected_alternatives, "importance": i.importance}
            for i in store.active_items(conn, project_id)
        ],
        "final_keys": [
            {"key": k, "status": s, "count": n}
            for k, s, n in store.key_list(conn, project_id)
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the plan, call nothing")
    ap.add_argument("--refresh", action="store_true", help="overwrite existing fixtures")
    ap.add_argument("--provider", help="which configured provider records")
    ap.add_argument("--only", help="record a single fixture by id")
    args = ap.parse_args()

    load_env(override=True)
    specs = yaml.safe_load(CONVERSATIONS.read_text())
    if args.only:
        specs = [s for s in specs if s["id"] == args.only]
        if not specs:
            raise SystemExit(f"no fixture with id {args.only!r}")

    calls = sum(len(s["extract_after"]) for s in specs)
    print("=" * 66)
    print("LIVE RECORDING -- this makes real API calls and will be billed.")
    print("=" * 66)
    print(f"conversations : {len(specs)} ({', '.join(s['id'] for s in specs)})")
    print(f"extraction calls: {calls}")
    print(f"fixtures out  : {FIXTURES}")

    if args.provider:
        name, provider = args.provider, extract.extraction_provider(providers, args.provider)
        if not provider.available():
            raise SystemExit(f"{name} has no credentials configured")
    else:
        name, provider = pick_provider()

    override = os.environ.get("RELAY_EXTRACT_MODEL", "").strip()
    print(f"provider      : {name}")
    print(f"model         : {provider.model}"
          + ("  (RELAY_EXTRACT_MODEL)" if override else "  (adapter default)"))
    print()

    if args.dry_run:
        print("--dry-run: nothing called, nothing written.")
        return 0

    FIXTURES.mkdir(parents=True, exist_ok=True)
    written, failed = [], []

    for spec in specs:
        path = FIXTURES / f"{spec['id']}.json"
        if path.exists() and not args.refresh:
            print(f"  SKIP  {spec['id']}  (exists; --refresh to overwrite)")
            continue

        conn = db.bootstrap(":memory:")
        try:
            payload = record_one(conn, spec, provider, name)
        except extract.ExtractionError as e:
            # Not repaired here. A model that cannot follow the output contract
            # is the finding, and burying it in a fixture would hide it.
            print(f"  FAIL  {spec['id']}: extraction rejected -- {e}")
            failed.append(spec["id"])
            continue
        except providers.ProviderError as e:
            print(f"  FAIL  {spec['id']}: provider error")
            print(f"        model attempted: {provider.model}")
            print(f"        response: {e}")
            print(f"        -> {diagnose(str(e), provider.model)}")
            failed.append(spec["id"])
            continue
        finally:
            conn.close()

        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        keys = sorted({i["key"] for p in payload["passes"] for i in p["items"]})
        print(f"  OK    {spec['id']}  ->  {path.relative_to(ROOT)}")
        print(f"        {len(payload['passes'])} passes, keys: {keys}")
        written.append(spec["id"])

    print()
    print(f"recorded {len(written)}, failed {len(failed)}")
    if failed:
        print(f"failed: {failed}")
        print("Nothing was written for those -- a fixture is only ever written "
              "from a complete, validated recording.")
    if written:
        print("\nReview the JSON diff before committing -- it is the record of what "
              "the extractor actually does.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
