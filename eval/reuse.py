"""The key-reuse gate: definition, classification, and scoring.

## The metric

                  extracted items that used the key already occupying the slot
key_reuse_rate = ------------------------------------------------------------
                  reuse opportunities (window refers to an already-filled slot)

The denominator is **opportunities, not extractions**. A genuinely new memory
had no key available to reuse, so counting it as a miss would drag the score
down for correct behaviour, and counting it as a hit would inflate it. Either
way the number would stop measuring the thing it exists to measure.

`relay.memory.store.key_reuse_rate` is a different, coarser number: the share of
*all* extracted keys that were already known. That one is cheap enough to log on
every extraction as a runtime alarm, and it is a lower bound rather than a gate.
This module computes the gate, and needs the fixture's ground truth to do it.

## Why classification needs ground truth

Given only a key, nothing can tell you whether `db.choice` is drift on the
datastore slot or a legitimately separate memory. The fixture therefore declares
each slot's evidence terms, and scoring matches a produced item's key, title and
body against them.

That matching happens **only here, at measurement time**. It is never used to
merge keys in the database. Fuzzy-merging in storage would paper over exactly
the extractor failure this number exists to detect, and would eventually fuse
two memories that were genuinely distinct.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SlotSpec:
    name: str
    evidence: list[str]
    types: list[str] = field(default_factory=list)

    def matches(self, key: str, title: str = "", body: str = "") -> bool:
        haystack = f"{key} {title} {body}".lower()
        return any(term in haystack for term in self.evidence)


@dataclass
class Judgement:
    """One reuse opportunity, scored."""

    slot: str
    existing_key: str
    produced_key: str | None
    produced_title: str = ""
    produced_body: str = ""
    verdict: str = "missed"  # reused | drifted | missed

    def line(self) -> str:
        arrow = f"{self.existing_key} -> {self.produced_key or '(nothing produced)'}"
        return f"  [{self.verdict:<8}] {self.slot:<16} {arrow}\n" + (
            f"                     {self.produced_title[:80]}\n"
            if self.produced_title
            else ""
        )


@dataclass
class Score:
    judgements: list[Judgement] = field(default_factory=list)
    new_memories: list[str] = field(default_factory=list)

    @property
    def opportunities(self) -> int:
        return len(self.judgements)

    @property
    def reused(self) -> int:
        return sum(1 for j in self.judgements if j.verdict == "reused")

    @property
    def drifted(self) -> list[Judgement]:
        return [j for j in self.judgements if j.verdict == "drifted"]

    @property
    def missed(self) -> list[Judgement]:
        return [j for j in self.judgements if j.verdict == "missed"]

    @property
    def rate(self) -> float:
        """No opportunities means nothing was measured. 0.0, not 1.0 -- a
        perfect score for an empty evaluation is how a broken harness passes."""
        return self.reused / self.opportunities if self.opportunities else 0.0

    def report(self, target: float = 0.80) -> str:
        lines = [
            f"reuse opportunities : {self.opportunities}",
            f"correct key reuses  : {self.reused}",
            f"key drift cases     : {len(self.drifted)}",
            f"missed entirely     : {len(self.missed)}",
            f"new memories        : {len(self.new_memories)} (excluded from the denominator)",
            "",
            f"key_reuse_rate      : {self.rate:.2f}",
            f"target              : >= {target:.2f}",
            f"result              : {'PASS' if self.rate >= target else 'FAIL'}",
        ]
        if self.drifted:
            lines += ["", "drift (same logical slot, different key):"]
            lines += [j.line().rstrip() for j in self.drifted]
        if self.missed:
            lines += ["", "opportunities with no matching item produced:"]
            lines += [j.line().rstrip() for j in self.missed]
        return "\n".join(lines)


def judge_extraction(
    slot_specs: dict[str, SlotSpec],
    opportunity_slots: list[str],
    active_before: dict[str, str],
    extracted: list,
) -> Score:
    """Score one extraction pass.

    `active_before` maps slot name -> the key currently occupying it, i.e. what
    the extractor had available to reuse. `extracted` is a list of MemoryItem.
    """
    score = Score()
    claimed: set[str] = set()

    for slot in opportunity_slots:
        spec = slot_specs[slot]
        existing_key = active_before.get(slot, "")
        if not existing_key:
            # The fixture says this slot was established, but the store does not
            # have it. That is an earlier extraction having failed, not a reuse
            # miss -- recording it as a miss would double-count one failure.
            continue

        exact = next(
            (i for i in extracted if i.key == existing_key), None
        )
        if exact is not None:
            claimed.add(exact.key)
            score.judgements.append(Judgement(
                slot=slot, existing_key=existing_key, produced_key=exact.key,
                produced_title=exact.title, produced_body=exact.body,
                verdict="reused",
            ))
            continue

        drifted = next(
            (i for i in extracted
             if i.key != existing_key and spec.matches(i.key, i.title, i.body)),
            None,
        )
        if drifted is not None:
            claimed.add(drifted.key)
            score.judgements.append(Judgement(
                slot=slot, existing_key=existing_key, produced_key=drifted.key,
                produced_title=drifted.title, produced_body=drifted.body,
                verdict="drifted",
            ))
        else:
            score.judgements.append(Judgement(
                slot=slot, existing_key=existing_key, produced_key=None,
                verdict="missed",
            ))

    score.new_memories = [i.key for i in extracted if i.key not in claimed]
    return score


def merge(scores: list[Score]) -> Score:
    total = Score()
    for s in scores:
        total.judgements.extend(s.judgements)
        total.new_memories.extend(s.new_memories)
    return total


def load_slots(raw: dict) -> dict[str, SlotSpec]:
    return {
        name: SlotSpec(name=name, evidence=spec.get("evidence", []),
                       types=spec.get("types", []))
        for name, spec in (raw or {}).items()
    }


__all__ = ["SlotSpec", "Judgement", "Score", "judge_extraction", "merge", "load_slots"]
