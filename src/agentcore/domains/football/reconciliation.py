"""Conservative, explicit matching of independent football observations."""

from typing import Literal

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.repositories import identity


class Decision(Contract):
    reference: str
    candidate: str
    state: Literal["match", "conflict", "unmapped"]
    reasons: tuple[str, ...]


def regulation(fixture: Fixture) -> tuple[int, int] | None:
    result = fixture.result
    if result is None:
        return None
    if result.regulation is not None:
        return result.regulation
    if fixture.competition.startswith("uefa_") and (
        fixture.stage != "LEAGUE_STAGE" and not (fixture.stage or "").startswith("League,")
    ):
        return None
    return result.home, result.away


def reconcile(
    primary: Fixture, secondary: Fixture, aliases: dict[tuple[str, str], str]
) -> Decision:
    def key(item: Fixture, label: str) -> str:
        return aliases.get((item.source.provider, label), label)

    a = (
        primary.competition,
        primary.season,
        primary.stage,
        key(primary, primary.home.id),
        key(primary, primary.away.id),
    )
    b = (
        secondary.competition,
        secondary.season,
        secondary.stage,
        key(secondary, secondary.home.id),
        key(secondary, secondary.away.id),
    )
    ids = {"reference": identity(primary), "candidate": identity(secondary)}
    if a != b or (primary.competition.startswith("uefa_") and not primary.stage):
        return Decision(**ids, state="unmapped", reasons=("identity_or_stage_not_verified",))
    reasons = []
    first, second = regulation(primary), regulation(secondary)
    if first is not None and second is not None and first != second:
        return Decision(**ids, state="conflict", reasons=("regulation_score_conflict",))
    if primary.kickoff != secondary.kickoff or primary.source_date != secondary.source_date:
        reasons.append("schedule_or_precision_differs")
    if primary.status != secondary.status:
        reasons.append("status_differs")
    if (
        primary.result is not None
        and secondary.result is not None
        and (first is None or second is None)
    ):
        reasons.append("regulation_score_not_comparable")
    return Decision(**ids, state="match", reasons=tuple(reasons))
