"""Measure stored outcomes on independent and explicitly matched fixture populations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import sqrt
from statistics import mean
from typing import Any

from agentcore.domains.football.daily.evaluation import Evaluation, Settlement
from agentcore.domains.football.daily.forecast_reports import ISTANBUL, ForecastReport
from agentcore.domains.football.daily.presentation import decimal, percent

REFERENCE_LANES = {"reference", "count_reference", "candidate_reference"}
LANE_ORDER = {"adaptive": 0, "joint": 1, "count": 2, "candidate": 3}


def model_key(evaluation: Evaluation) -> str:
    if evaluation.lane == "reference":
        return "reference"
    if evaluation.lane in {"adaptive", "joint", "count"}:
        return f"factor-challenger:{evaluation.artifact}"
    if evaluation.lane == "candidate":
        return evaluation.artifact
    return f"{evaluation.lane}:{evaluation.artifact}"


@dataclass(frozen=True)
class Sample:
    snapshot: Settlement
    evaluation: Evaluation

    @property
    def model(self) -> str:
        return model_key(self.evaluation)


def samples(records: list[Settlement], category: str, model: str | None = None) -> list[Sample]:
    return [
        Sample(record, value)
        for record in records
        for value in record.evaluations
        if value.event == category and (not model or model in {model_key(value), value.version})
    ]


def independent(entries: list[Sample]) -> list[Sample]:
    """At most one pre-match record per fixture, event and exact model artifact."""
    picked: dict[tuple[str, str, str], Sample] = {}
    ordered = sorted(
        entries,
        key=lambda row: (
            row.snapshot.forecast_at,
            LANE_ORDER.get(row.evaluation.lane, 0),
            row.snapshot.forecast,
        ),
    )
    for row in ordered:
        picked.setdefault((row.snapshot.fixture, row.model, row.evaluation.event), row)
    return list(picked.values())


def average(values: list[float]) -> float | None:
    return mean(values) if values else None


def calibration(values: list[Evaluation]) -> float | None:
    buckets: dict[int, list[float]] = defaultdict(list)
    for value in values:
        probability = (
            value.event_probability
            if value.operation == "threshold"
            else value.predicted_probability
        )
        actual = value.observed if value.operation == "threshold" else value.correct
        if probability is not None and actual is not None:
            buckets[min(4, int(5 * probability))].append(probability - actual)
    n = sum(map(len, buckets.values()))
    return sum(abs(sum(error)) for error in buckets.values()) / n if n else None


def metrics(entries: list[Sample]) -> dict[str, Any]:
    states = Counter(row.evaluation.state for row in entries)
    values = [row.evaluation for row in entries if row.evaluation.state == "settled"]
    classified = [value for value in values if value.correct is not None]
    errors = [value.error for value in values if value.error is not None]
    in_interval = [
        float(value.interval_covered) for value in values if value.interval_covered is not None
    ]
    actual_classes: Counter[int] = Counter(
        value.observed for value in classified if value.observed is not None
    )
    correct_classes = Counter(value.observed for value in classified if value.correct)
    hit = sum(value.correct is True for value in classified)
    return {
        "count": len(values),
        "pending": states["pending"],
        "unavailable": states["unavailable"],
        "correct": hit if classified else None,
        "incorrect": len(classified) - hit if classified else None,
        "accuracy": hit / len(classified) if classified else None,
        "balanced_accuracy": mean(
            correct_classes[key] / count for key, count in actual_classes.items()
        )
        if len(actual_classes) >= 2
        else None,
        "brier": average([value.brier for value in values if value.brier is not None]),
        "log_loss": average([value.log_loss for value in values if value.log_loss is not None]),
        "ece": calibration(values),
        "mae": average([abs(error) for error in errors]),
        "bias": average(errors),
        "rmse": sqrt(mean(error**2 for error in errors)) if errors else None,
        "interval_coverage": average(in_interval),
        "interval_nominal": 0.90 if in_interval else None,
        "interval_mass": average(
            [value.interval_mass for value in values if value.interval_mass is not None]
        ),
        "interval_width": average(
            [float(value.interval_width) for value in values if value.interval_width is not None]
        ),
    }


def paired(entries: list[Sample]) -> list[dict[str, Any]]:
    reference = {
        (
            row.snapshot.forecast,
            row.snapshot.fixture,
            row.evaluation.event,
            row.evaluation.lane,
            row.evaluation.artifact,
        ): row
        for row in entries
        if row.evaluation.lane in REFERENCE_LANES and row.evaluation.state == "settled"
    }
    pairs: dict[str, list[tuple[Sample, Sample]]] = defaultdict(list)
    candidates = []
    matches: dict[tuple[str, str, str, str], Sample] = {}
    for row in entries:
        item = row.evaluation
        if item.lane in REFERENCE_LANES or item.state != "settled":
            continue
        lane, artifact = {
            "count": ("count_reference", item.artifact),
            "candidate": ("candidate_reference", item.artifact),
        }.get(item.lane, ("reference", "fixed-venue-rate-formula"))
        baseline = reference.get(
            (row.snapshot.forecast, row.snapshot.fixture, item.event, lane, artifact)
        )
        if baseline and baseline.evaluation.observed == item.observed:
            candidates.append(row)
            matches[row.snapshot.forecast, row.snapshot.fixture, item.event, row.model] = baseline
    for row in independent(candidates):
        baseline = matches[
            row.snapshot.forecast, row.snapshot.fixture, row.evaluation.event, row.model
        ]
        pairs[row.model].append((row, baseline))
    return [
        {
            "model": model,
            "version": rows[0][0].evaluation.version,
            "fixtures": len(rows),
            "adaptive": metrics([row for row, _ in rows]),
            "reference": metrics([base for _, base in rows]),
        }
        for model, rows in pairs.items()
    ]


def revision_metrics(records: list[Settlement], revisions: dict[str, str]) -> dict[str, Any]:
    by_snapshot = {(row.forecast, row.fixture): row for row in records}
    latest: dict[str, Settlement] = {}
    for row in sorted(records, key=lambda row: (row.forecast_at, row.forecast)):
        if row.forecast in revisions:
            latest[row.fixture] = row

    def primary(row: Settlement) -> dict[str, Evaluation]:
        events: dict[str, Evaluation] = {}
        for value in sorted(row.evaluations, key=lambda value: LANE_ORDER.get(value.lane, 4)):
            if value.lane in LANE_ORDER or value.lane == "reference":
                events.setdefault(value.event, value)
        return events

    groups: dict[str, list[tuple[Sample, Sample]]] = defaultdict(list)
    for fixture, new in latest.items():
        old = by_snapshot.get((revisions[new.forecast], fixture))
        if not old or old.kickoff != new.kickoff:
            continue
        prior = primary(old)
        for event, updated in primary(new).items():
            before = prior.get(event)
            if (
                before
                and before.state == updated.state == "settled"
                and before.observed is not None
                and before.observed == updated.observed
            ):
                groups[event].append((Sample(old, before), Sample(new, updated)))
    return {
        event: {
            "fixtures": len(rows),
            "morning": metrics([old for old, _ in rows]),
            "latest": metrics([new for _, new in rows]),
        }
        for event, rows in groups.items()
    }


def summary_lines(records: list[Settlement], reports: list[ForecastReport]) -> list[str]:
    reports = [
        item
        for item in reports
        if any(row.forecast == item.forecast and row.fixture in item.fixtures for row in records)
    ]
    selected = max(reports, key=lambda item: item.delivered_at, default=None)
    if selected:
        included = {
            key
            for report in reports
            if report.forecast == selected.forecast
            for key in report.fixtures
        }
        records = [
            row for row in records if row.forecast == selected.forecast and row.fixture in included
        ]
        label = f"Telegram tahmini · {selected.forecast_at.astimezone(ISTANBUL):%d.%m %H:%M} TSİ"
    else:
        label = "Maç ve kategori başına ilk doğrulanmış tahmin"
    if not records:
        return ["Bu dönem için karşılaştırılabilecek maç önü kaydı yok."]
    fixture_count = len({row.fixture for row in records})

    def primary(event: str) -> list[Sample]:
        chosen: dict[str, Sample] = {}
        entries = sorted(
            samples(records, event),
            key=lambda row: (
                row.snapshot.forecast_at,
                LANE_ORDER.get(row.evaluation.lane, 9),
                row.snapshot.forecast,
            ),
        )
        for row in entries:
            chosen.setdefault(row.snapshot.fixture, row)
        return list(chosen.values())

    def by_version(entries: list[Sample]) -> dict[str, list[Sample]]:
        grouped: dict[str, list[Sample]] = defaultdict(list)
        for entry in entries:
            grouped[entry.evaluation.version].append(entry)
        return grouped

    result = primary("result")
    scores = metrics(result)
    versions = by_version(result)
    lines = [label, f"Maç sonucu {scores['count']}/{fixture_count} değerlendirildi."]
    for version, entries in versions.items():
        score = metrics(entries)
        if score["count"]:
            lines.append(
                f"{version} · {score['correct']} doğru, {score['incorrect']} yanlış"
                f" · {percent(score['accuracy'])}"
            )
    counts = [
        ("total_goals", "Toplam gol"),
        ("corners", "Korner"),
        ("yellow_cards", "Sarı kart"),
        ("red_cards", "Kırmızı kart"),
        ("shots", "Şut"),
        ("shots_on_target", "İsabetli şut"),
    ]
    measured: dict[str, list[str]] = defaultdict(list)
    waiting, missing = [], []
    for event, name in counts:
        entries = primary(event)
        score = metrics(entries)
        for version, version_entries in by_version(entries).items():
            group = metrics(version_entries)
            if group["mae"] is not None:
                measured[version].append(f"{name} {decimal(group['mae'])} ({group['count']} maç)")
        if score["pending"]:
            waiting.append(f"{name} {score['pending']}")
        absent = fixture_count - len(entries) + score["unavailable"]
        if absent:
            missing.append(f"{name} {absent}")
    for version, measurements in measured.items():
        lines.append(f"Ortalama mutlak hata · {version} · " + " · ".join(measurements))
    if waiting:
        lines.append("Bekleyen maçlar · " + " · ".join(waiting))
    if missing:
        lines.append("Değerlendirilemeyen maçlar · " + " · ".join(missing))
    for pair in paired(samples(records, "result")):
        adaptive, reference = pair["adaptive"], pair["reference"]
        lines.append(
            f"Aynı {pair['fixtures']} maç · {pair['version']} {percent(adaptive['accuracy'])}"
            f" · referans {percent(reference['accuracy'])}"
        )
    return lines
