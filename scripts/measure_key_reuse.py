#!/usr/bin/env python3
"""Measure key reuse against a real model over the 60-message fixture.

    python scripts/measure_key_reuse.py --dry-run
    python scripts/measure_key_reuse.py

Six extraction calls, one per ten messages, matching the running cadence.

This is a measurement, not a test to pass. If the rate comes in under the 0.80
gate, the answer is to read the drift table it prints and improve the prompt --
not to lower the gate. A number that has been adjusted until it is green is
worth less than no number.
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

from eval import reuse  # noqa: E402
from relay import db, load_env, providers  # noqa: E402
from relay.memory import extract, store  # noqa: E402

FIXTURE = ROOT / "eval" / "reuse_conversation.yaml"
RESULTS = ROOT / "results"
TARGET = 0.80


def slot_of(specs: dict[str, reuse.SlotSpec], item) -> str | None:
    for name, spec in specs.items():
        if spec.matches(item.key, item.title, item.body):
            return name
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--provider")
    ap.add_argument("--target", type=float, default=TARGET)
    args = ap.parse_args()

    load_env(override=True)
    spec = yaml.safe_load(FIXTURE.read_text())
    slots = reuse.load_slots(spec["slots"])
    cuts = spec["extract_after"]

    print("=" * 66)
    print("LIVE MEASUREMENT -- this makes real API calls and will be billed.")
    print("=" * 66)
    print(f"fixture         : {FIXTURE.relative_to(ROOT)}")
    print(f"messages        : {len(spec['messages'])}")
    print(f"extraction calls: {len(cuts)}  (at messages {cuts})")

    name = args.provider or next(
        (n for n in providers.available() if n != "mock"), None
    )
    if not name:
        raise SystemExit(
            "No live provider configured. "
            "Run `python scripts/verify_live.py --doctor` to see what is set."
        )
    provider = extract.extraction_provider(providers, name)
    if not provider.available():
        raise SystemExit(f"{name} has no credentials configured")

    override = os.environ.get("RELAY_EXTRACT_MODEL", "").strip()
    print(f"provider        : {name}")
    print(f"model           : {provider.model}"
          + ("  (RELAY_EXTRACT_MODEL)" if override else "  (adapter default)"))
    print()
    if args.dry_run:
        print("--dry-run: nothing called.")
        return 0

    conn = db.bootstrap(":memory:")
    project_id = db.create_project(conn, "reuse-eval", "")
    cid = db.create_conversation(conn, project_id, "60-message reuse evaluation")

    flat: list[tuple[str, str]] = []
    for role, content in spec["messages"]:
        flat.append((role, content))

    scores, per_pass, failures = [], [], 0
    sent = 0

    for cut in cuts:
        while sent < cut:
            role, content = flat[sent]
            db.add_message(conn, cid, role, content)
            sent += 1

        # What the extractor has available to reuse, mapped to logical slots.
        active_before = {}
        for item in store.active_items(conn, project_id):
            slot = slot_of(slots, item)
            if slot and slot not in active_before:
                active_before[slot] = item.key

        try:
            result = extract.extract(conn, project_id, cid, provider, apply=True)
        except extract.ExtractionError as e:
            print(f"  msg {cut:>3}: EXTRACTION REJECTED -- {e}")
            failures += 1
            continue
        except providers.ProviderError as e:
            from scripts.record_extractions import diagnose

            print(f"  msg {cut:>3}: PROVIDER ERROR")
            print(f"           model attempted: {provider.model}")
            print(f"           response: {e}")
            print(f"           -> {diagnose(str(e), provider.model)}")
            print("\nAborting. A partial run would produce a rate computed over "
                  "fewer opportunities than the fixture defines.")
            return 2

        score = reuse.judge_extraction(
            slots, spec["opportunities"].get(cut, []), active_before, result.items
        )
        scores.append(score)
        per_pass.append({
            "after_message": cut,
            "active_before": active_before,
            "opportunities": spec["opportunities"].get(cut, []),
            "produced": [{"key": i.key, "type": i.type, "title": i.title}
                         for i in result.items],
            "verdicts": [{"slot": j.slot, "existing": j.existing_key,
                          "produced": j.produced_key, "verdict": j.verdict}
                         for j in score.judgements],
        })
        opp = score.opportunities
        print(f"  msg {cut:>3}: {len(result.items)} items, "
              f"{opp} opportunit{'y' if opp == 1 else 'ies'}, "
              f"{score.reused} reused, {len(score.drifted)} drifted")

    total = reuse.merge(scores)
    print()
    print(total.report(args.target))

    print()
    print("full key list for this project:")
    for key, status, n in store.key_list(conn, project_id):
        print(f"  {key:<34} {status:<11} {n}")
    if failures:
        print(f"\n{failures} extraction(s) were rejected by the parser and dropped.")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "key_reuse.json"
    out.write_text(json.dumps({
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provider": name,
        "model": provider.model,          # the model, never the key
        "target": args.target,
        "opportunities": total.opportunities,
        "reused": total.reused,
        "drifted": [{"slot": j.slot, "existing_key": j.existing_key,
                     "produced_key": j.produced_key, "title": j.produced_title}
                    for j in total.drifted],
        "missed": [{"slot": j.slot, "existing_key": j.existing_key}
                   for j in total.missed],
        "new_memories": total.new_memories,
        "key_reuse_rate": round(total.rate, 4),
        "extraction_failures": failures,
        "passes": per_pass,
    }, indent=2) + "\n")
    print(f"\nwritten: {out.relative_to(ROOT)}")

    conn.close()
    if total.rate < args.target:
        print("\nBelow the gate. Read the drift table above and improve the "
              "extraction prompt. Do not lower the target.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
