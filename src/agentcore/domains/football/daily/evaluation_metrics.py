"""Measure stored outcomes on independent and explicitly matched fixture populations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isclose, sqrt
from statistics import mean
from typing import Any, Literal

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


def expectation_direction(value: Evaluation) -> Literal["above", "below", "equal"] | None:
    if value.operation != "count" or value.observed is None or value.expected is None:
        return None
    if isclose(value.observed, value.expected, rel_tol=1e-10, abs_tol=1e-10):
        return "equal"
    return "above" if value.observed > value.expected else "below"


def outcome_tie(value: Evaluation) -> bool:
    return value.operation == "threshold" and value.event_probability == 0.5


def metrics(entries: list[Sample]) -> dict[str, Any]:
    states = Counter(row.evaluation.state for row in entries)
    values = [row.evaluation for row in entries if row.evaluation.state == "settled"]
    classified = [value for value in values if value.correct is not None and not outcome_tie(value)]
    directions = Counter(expectation_direction(value) for value in values)
    numeric = sum(directions[p] for p in ("above", "below", "equal"))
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
        "eligible": len(entries),
        "count": len(values),
        "pending": states["pending"],
        "probability_ties": sum(outcome_tie(value) for value in values),
        "expected_above": directions["above"],
        "expected_below": directions["below"],
        "expected_equal": directions["equal"],
        "expected_exceedance_rate": directions["above"] / numeric if numeric else None,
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
    exceedance = []
    for event, name in counts:
        score = metrics(primary(event))
        if score["expected_exceedance_rate"] is not None:
            exceedance.append(f"{name} {score['expected_above']}/{score['count']}")
    if exceedance:
        lines.append("Gerçekleşen sayı beklentiyi aştı · " + " · ".join(exceedance))
    thresholds = {}
    for event in ("total_goals_at_least_3", "corners_at_least_10", "yellow_cards_at_least_5"):
        target_scores = metrics(primary(event))
        if target_scores["accuracy"] is not None:
            label, _, level = event.rpartition("_at_least_")
            thresholds[f"{CATEGORY_LABELS[label]} ≥{level}"] = target_scores
    if thresholds:
        lines.append(
            "Maç önü eşik doğruluğu · "
            + " · ".join(
                f"{name} {stats['correct']}/{stats['correct'] + stats['incorrect']}"
                for name, stats in thresholds.items()
            )
        )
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


CATEGORY_LABELS = {
    "result": "Maç sonucu",
    "both_score": "İki takım da gol atar",
    "total_goals": "Toplam gol",
    "home_goals": "Ev sahibi golü",
    "away_goals": "Deplasman golü",
    "first_half_goals": "İlk yarı golü",
    "first_half_home_goals": "İlk yarı ev sahibi golü",
    "first_half_away_goals": "İlk yarı deplasman golü",
    "second_half_goals": "İkinci yarı golü",
    "second_half_home_goals": "İkinci yarı ev sahibi golü",
    "second_half_away_goals": "İkinci yarı deplasman golü",
    "corners": "Toplam korner",
    "home_corners": "Ev sahibi korneri",
    "away_corners": "Deplasman korneri",
    "yellow_cards": "Sarı kart",
    "red_cards": "Kırmızı kart",
    "shots": "Toplam şut",
    "home_shots": "Ev sahibi şutu",
    "away_shots": "Deplasman şutu",
    "shots_on_target": "Toplam isabetli şut",
    "home_shots_on_target": "Ev sahibi isabetli şutu",
    "away_shots_on_target": "Deplasman isabetli şutu",
    "fouls": "Faul",
}


def category_scorecards(
    current: list[Settlement], previous: list[Settlement]
) -> list[dict[str, Any]]:
    def groups(records: list[Settlement]) -> dict[tuple[str, str], list[Sample]]:
        result: dict[tuple[str, str], list[Sample]] = defaultdict(list)
        for row in independent(
            [Sample(record, value) for record in records for value in record.evaluations]
        ):
            result[row.evaluation.event, row.model].append(row)
        return result

    old = groups(previous)
    cards = []
    entries = [Sample(record, value) for record in current for value in record.evaluations]
    by_event: dict[str, list[Sample]] = defaultdict(list)
    for row in entries:
        by_event[row.evaluation.event].append(row)
    reference = {
        (event, str(row["model"])): row
        for event, values in by_event.items()
        for row in paired(values)
    }
    for (event, model), values in sorted(groups(current).items()):
        item = values[0].evaluation
        cards.append(
            {
                "event": event,
                "family": item.family,
                "operation": item.operation,
                "model": model,
                "version": item.version,
                "lane": item.lane,
                "current": metrics(values),
                "previous": metrics(prior) if (prior := old.get((event, model))) else None,
                "paired": reference.get((event, model)),
            }
        )
    return cards


def match_evaluation_lines(
    records: list[Settlement],
    teams: dict[str, tuple[str, str]],
) -> list[str]:
    lines = []
    primary: dict[str, Settlement] = {}
    for record in sorted(records, key=lambda row: (row.forecast_at, row.forecast)):
        primary.setdefault(record.fixture, record)
    for record in sorted(primary.values(), key=lambda row: row.kickoff or row.forecast_at):
        if record.fixture not in teams:
            continue
        home, away = teams[record.fixture]
        score = record.outcome.score
        lines.extend(
            ["", f"{home} – {away} · {f'{score[0]}–{score[1]}' if score else 'Sonuç bekleniyor'}"]
        )
        ordered = sorted(record.evaluations, key=lambda value: LANE_ORDER.get(value.lane, 9))
        selected: dict[str, Evaluation] = {}
        for value in ordered:
            selected.setdefault(value.event, value)
        for key, title in CATEGORY_LABELS.items():
            if not (item := selected.get(key)):
                continue
            if item.state != "settled":
                status = "Sonuç bekleniyor" if item.state == "pending" else "Değerlendirilemedi"
                lines.append(f"• {title} · {status}")
            elif (
                item.observed is not None
                and item.operation == "class"
                and item.predicted is not None
            ):
                labels = (
                    ("Ev sahibi", "Beraberlik", "Deplasman")
                    if key == "result"
                    else ("Hayır", "Evet")
                )
                verdict = "✅" if item.correct else "❌"
                lines.append(
                    f"• {title} · {labels[item.predicted]} → {labels[item.observed]} {verdict}"
                )
            elif (
                item.expected is not None
                and item.absolute_error is not None
                and (direction := expectation_direction(item))
            ):
                wording = {
                    "above": "Beklentiyi aştı ✅",
                    "equal": "Beklentiye eşit",
                    "below": "Beklentinin altında",
                }
                lines.append(
                    f"• {title} · {decimal(item.expected)} → {item.observed} · "
                    f"{wording[direction]} · Mutlak hata {decimal(item.absolute_error)}"
                )
        thresholds = [
            v
            for v in selected.values()
            if v.operation == "threshold"
            and v.state == "settled"
            and v.event_probability is not None
        ]
        if thresholds:
            lines.append("Maç öncesi eşik tahminleri")
            for value in thresholds:
                assert value.event_probability is not None
                prefix, separator, suffix = value.event.rpartition("_at_least_")
                label = (
                    CATEGORY_LABELS.get(prefix, prefix.replace("_", " "))
                    if separator
                    else value.event
                )
                target = f"{label} ≥{suffix}" if separator else label
                predicted = (
                    "Eşit olasılık"
                    if outcome_tie(value)
                    else "Evet"
                    if value.predicted
                    else "Hayır"
                )
                actual = "Evet" if value.observed else "Hayır"
                verdict = "—" if outcome_tie(value) else "✅" if value.correct else "❌"
                lines.append(
                    f"• {target} · {predicted} → {actual} {verdict}"
                    f" · {percent(value.event_probability)}"
                )
    return lines
