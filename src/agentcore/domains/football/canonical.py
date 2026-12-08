"""Reconcile partial observations without silently replacing verified fields."""

from typing import Any

from agentcore.domains.football.contracts import Fixture, SourceObservation

AUTHORITY = {"football_data": 3, "openligadb": 2, "football_charts": 2, "pitchapi": 2}
VOID = {"postponed", "cancelled", "abandoned"}


def field_source(item: Fixture, field: str) -> SourceObservation:
    return item.field_sources.get(field) or item.corroboration or item.source


def authority(source: SourceObservation) -> int:
    return AUTHORITY.get(source.provider, 1)


def newer(incoming: SourceObservation, previous: SourceObservation) -> bool:
    if incoming.published_at and previous.published_at:
        return incoming.published_at > previous.published_at
    return incoming.retrieved_at > previous.retrieved_at


def may_correct(incoming: SourceObservation, previous: SourceObservation) -> bool:
    rank = authority(incoming)
    return (
        rank >= 2
        and (rank > authority(previous) or incoming.provider == previous.provider)
        and newer(incoming, previous)
    )


def reconcile_fields(old: Fixture, incoming: Fixture) -> tuple[Fixture, dict[str, str]]:
    updates: dict[str, Any] = {}
    conflicts: dict[str, str] = {}
    sources = {**old.field_sources, **incoming.field_sources}

    def keep(field: str, reason: str | None = None) -> None:
        updates[field] = getattr(old, field)
        sources[field] = field_source(old, field)
        if reason:
            conflicts[field] = reason

    schedule = field_source(incoming, "kickoff")
    previous_schedule = field_source(old, "kickoff")
    allowed_move = may_correct(schedule, previous_schedule)
    if incoming.status in VOID and (old.kickoff or old.result):
        if allowed_move and old.result is None:
            updates["kickoff"] = None
            sources["kickoff"] = schedule
        else:
            keep("status", "unverified_status_change")
            keep("source_date")
            keep("kickoff")
    elif old.kickoff is not None:
        if incoming.kickoff is None:
            keep("kickoff")
            keep(
                "source_date",
                "date_without_verified_time" if incoming.source_date != old.source_date else None,
            )
        elif incoming.kickoff != old.kickoff:
            if allowed_move and old.result is None:
                sources["kickoff"] = schedule
            else:
                keep("kickoff", "conflicting_kickoff")
                keep("source_date")
        elif authority(schedule) < authority(previous_schedule):
            keep("kickoff")
            keep("source_date")
    elif old.status in VOID and not allowed_move:
        keep("status", "unverified_reinstatement")
        keep("source_date")
        keep("kickoff")
    elif incoming.kickoff is None and incoming.source_date != old.source_date and not allowed_move:
        keep("source_date", "date_without_verified_time")

    if incoming.result is not None and set(conflicts) & {"kickoff", "source_date", "status"}:
        keep("result", "score_for_unverified_schedule")
        keep("status")
        return incoming.model_copy(update={**updates, "field_sources": sources}), conflicts

    if old.result is not None:
        prior = old.result
        result = incoming.result
        previous_score = field_source(old, "result")
        score = field_source(incoming, "result")
        if result is None:
            keep("result")
            keep("status")
        elif (result.home, result.away, result.regulation or (result.home, result.away)) != (
            prior.home,
            prior.away,
            prior.regulation or (prior.home, prior.away),
        ):
            if may_correct(score, previous_score) and score.published_at is not None:
                sources["result"] = score
                if result.half_time is None:
                    sources.pop("half_time", None)
            else:
                keep("result", "conflicting_score")
                keep("status")
        else:
            if authority(score) < authority(previous_score) or (
                score.published_at
                and previous_score.published_at
                and score.published_at < previous_score.published_at
            ):
                keep("result")
            else:
                if "result" in sources or authority(score) > authority(previous_score):
                    sources["result"] = score
                additions = {}
                for part in ("regulation", "extra_time", "penalties", "half_time"):
                    before, after = getattr(prior, part), getattr(result, part)
                    part_source = (
                        field_source(old, part) if part in old.field_sources else previous_score
                    )
                    if before is not None and (
                        after is None or (before != after and not may_correct(score, part_source))
                    ):
                        additions[part] = before
                        sources[part] = part_source
                        if after is not None:
                            conflicts[part] = "conflicting_score_detail"
                if additions:
                    updates["result"] = result.model_copy(update=additions)
            updates["status"] = "finished"

    if old.statistics is not None:
        if incoming.statistics is None:
            keep("statistics")
        else:
            retained = {
                key: value
                for key, value in old.statistics.model_dump().items()
                if value is not None and getattr(incoming.statistics, key) is None
            }
            if retained:
                updates["statistics"] = incoming.statistics.model_copy(update=retained)

    if (
        old.corroboration
        and incoming.corroboration is None
        and "kickoff" in updates
        and updates["kickoff"]
    ):
        updates["corroboration"] = old.corroboration
    return incoming.model_copy(update={**updates, "field_sources": sources}), conflicts
