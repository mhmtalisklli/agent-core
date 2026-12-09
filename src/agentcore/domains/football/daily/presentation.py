"""Summarize stored pre-match evidence for the owner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from agentcore.domains.football.daily.count_lifecycle import TITLES
from agentcore.domains.football.daily.math import expected_goals, valid
from agentcore.domains.football.daily.research_output import expected_counts, goal_output
from agentcore.domains.football.daily.scenarios import render_scenarios

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch, DailyRun

ISTANBUL = ZoneInfo("Europe/Istanbul")


def decimal(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def percent(value: float) -> str:
    return f"%{decimal(value * 100, 1)}"


def football_result(match: DailyMatch) -> str:
    output = goal_output(match)
    if output is None:
        reasons = {
            "preparation_unverified": "maç verisinin hazırlığı doğrulanamadı",
            "conflicting_model_evidence": "model girdilerindeki kaynaklar çelişiyor",
            "late_run": "maç başlangıcından önce kayıt oluşturulamadı",
            "insufficient_history": "maç geçmişi yetersiz",
            "cup_regulation_unreviewed": "bu organizasyon aşamasının kuralları doğrulanmadı",
            "kickoff_unverified": "başlama saati doğrulanamadı",
        }
        reason = reasons.get(
            match.abstention or "", "kullanılabilir maç sonucu dağılımı kaydedilmedi"
        )
        return f"Maç sonucu dağılımı yok. Nedeni {reason}."
    label = {
        "reference": "Referans",
        "research": "Deneysel",
        "shadow": "Deneysel izleme",
        "approved": "Doğrulanmış model",
    }[output.status]
    win, draw, away = output.probabilities["result"]
    finding = f"{label} · Ev {percent(win)} · Beraberlik {percent(draw)} · Dep. {percent(away)}"
    home_goals, away_goals = (
        output.probabilities.get(key, []) for key in ("home_goals", "away_goals")
    )
    if valid(home_goals) and valid(away_goals):
        home_mean, away_mean = map(expected_goals, (home_goals, away_goals))
        finding += f" · Beklenen gol {decimal(home_mean)}–{decimal(away_mean)}"
    if max(win, draw, away) < 0.5:
        finding += " · Sonuç olasılıkları bölünmüş"
    return finding


def context_line(match: DailyMatch) -> str:
    conflicting = {
        flag.removeprefix("conflict:") for flag in match.synthesis if flag.startswith("conflict:")
    }
    verified = {
        fact.factor: fact.value
        for fact in match.factors
        if fact.status == "verified" and fact.factor not in conflicting
    }
    indicators = []
    for key, label in (
        ("recent_form", "Form"),
        ("scoring", "gol ort."),
        ("opponent_strength", "güç puanı"),
    ):
        pair = verified.get(key)
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        home, away = pair
        if not isinstance(home, (int, float)) or not isinstance(away, (int, float)):
            continue
        direction = home - away
        if key == "opponent_strength":
            direction = direction if abs(direction) >= 10 else 0
            comparison = (
                "ev sahibi önde"
                if direction > 0
                else "deplasman önde"
                if direction < 0
                else "yakın"
            )
            indicators.append(f"{label} {comparison}")
        else:
            indicators.append(f"{label} {decimal(home)}–{decimal(away)}")
    if any(flag.startswith("conflict:") for flag in match.synthesis):
        indicators.append("kaynaklar bazı bağlam bilgilerinde uyuşmuyor")
    if not indicators:
        return "Form ve güç karşılaştırması için doğrulanmış veri yok."
    return " · ".join(indicators) + "."


def render(
    run: DailyRun,
    competitions: Mapping[str, str],
    *,
    audited: bool,
    results: Mapping[str, str] | None = None,
) -> list[str]:
    title = (
        "güncel maç öncesi araştırma"
        if run.revision_of
        else "gerçek fikstürlerle maç öncesi deneme"
        if run.mode == "prospective_test"
        else "günlük maç öncesi araştırma"
    )
    stamp = run.created_at.astimezone(ISTANBUL)
    lines = [f"Ali, {stamp:%d.%m.%Y %H:%M:%S} İstanbul · {title}"]
    if audited:
        lines.append(
            f"Bağımsız denetim: {len(run.rows)} maç geçti, {len(run.audit)} kayıt ayrıldı."
        )
    if not run.rows:
        return [*lines, "Raporlanabilir maç kaydı bulunamadı."]

    completeness = {
        (sum(fact.status == "verified" for fact in row.factors), len(row.factors))
        for row in run.rows
    }
    if len(completeness) == 1:
        known, total = next(iter(completeness))
        lines.append(
            f"Her maçta {total} bağlam alanından {known}’ü doğrulandı."
            if known == 4
            else f"Doğrulanmış bağlam (her maç): {known}/{total} alan."
        )
    categories = (
        ("starting_lineups", "ilk 11’ler"),
        ("injuries", "sakatlıklar"),
        ("suspensions", "cezalar"),
        ("formation", "dizilişler"),
        ("xg", "xG"),
    )
    common_missing = [
        label
        for key, label in categories
        if all(
            not any(f.factor == key and f.status == "verified" for f in row.factors)
            for row in run.rows
        )
    ]
    if common_missing:
        lines.append("Bu maçlarda doğrulanamadı: " + ", ".join(common_missing) + ".")
    if any(row.contributions for row in run.rows):
        lines.append(
            "Uzman katkıları: takım formu, yarış bağlamı ve gol modeli yerel kayıtlardan. "
            "İzinli haber kaynağı doğrulanamadı. Kadro kapsamı maç bazında değişiyor."
        )
    lines.append("Form: maç başına puan. Form, gol ortalaması ve beklenen gol sırası ev/deplasman.")
    if results is not None and not results:
        lines.append("Gerçek skorlar henüz doğrulanmadı.")
    for match in sorted(run.rows, key=lambda item: (item.kickoff is None, item.kickoff)):
        home, away = match.opposition
        league = competitions.get(match.competition, "Organizasyon adı doğrulanamadı")
        kickoff = (
            match.kickoff.astimezone(ISTANBUL).strftime("%d.%m %H:%M")
            if match.kickoff
            else "saat doğrulanamadı"
        )
        lines.extend(("", f"{home} – {away} · {league} · {kickoff}"))
        lines.append(football_result(match))
        if goal_output(match):
            lines.append(context_line(match))
        counts = expected_counts(match)
        estimates = [
            f"{title} {decimal(counts[key])}" for key, title in TITLES.items() if key in counts
        ]
        if estimates:
            lines.append("Araştırma ortalamaları · " + " · ".join(estimates))
        if match.contributions:
            by_field = {
                fact.factor: fact.value for fact in match.factors if fact.status == "verified"
            }
            details = []
            rest = by_field.get("rest_days")
            squad = by_field.get("registered_squads")
            if (
                isinstance(rest, list)
                and len(rest) == 2
                and all(isinstance(v, (int, float)) for v in rest)
            ):
                details.append(f"dinlenme {rest[0]} / {rest[1]} gün")
            if (
                isinstance(squad, list)
                and len(squad) == 2
                and all(isinstance(v, int) for v in squad)
            ):
                details.append(f"kayıtlı kadro {squad[0]} / {squad[1]} oyuncu")
            if by_field.get("starting_lineups"):
                details.append("iki ilk 11 doğrulandı")
            if details:
                lines.append("Bağlam · " + " · ".join(details) + ".")
        if match.scenario:
            scenario = render_scenarios(match.scenario)
            if scenario:
                lines.extend(scenario[:2])
        if match.factor_review:
            verified = sum(
                item.state != "missing_under_investigation"
                for item in match.factor_review.factors.values()
            )
            total = len(match.factor_review.factors)
            experiments = sum(
                item.research_mean is not None for item in match.factor_review.categories.values()
            )
            lines.append(
                f"{total} faktör değerlendirildi. {verified} faktör için kanıt veya senaryo var."
            )
            if experiments:
                lines.append(
                    f"{experiments} kategori çok değişkenli araştırma modelinde hesaplandı."
                )
        if results:
            lines.append("Gerçek skor: " + results.get(match.fixture, "henüz doğrulanmadı"))
    if run.evidence_version >= 8:
        lines.extend(
            (
                "",
                "Model durumu her maçta gösterilir. Maç sonrası performans ayrıca izlenir.",
            )
        )
        return lines
    lines.extend(
        (
            "",
            "Araştırma kalitesi: sınırlı. Poisson temeli, takımların gol sayılarını bağımsız "
            "varsayar. Skorun oyunu nasıl değiştirdiğini veya maç günü bağlamını "
            "doğrudan hesaba katmaz."
            " Denetim, kayıt ve hesap kontrollerinin geçtiğini gösterir.",
        )
    )
    return lines


def message_pages(lines: list[str], limit: int = 3800) -> list[str]:
    pages: list[str] = []
    page = ""
    for line in lines:
        if len(page) + len(line) + 1 > limit:
            if page:
                pages.append(page.rstrip())
            page = ""
        page = f"{page}\n{line}" if page else line
    if page:
        pages.append(page.rstrip())
    return pages


def digest(run: DailyRun) -> str:
    """Produce one concise, non-duplicated line per audited fixture."""
    if not run.rows:
        return "Bu zaman aralığında araştırmaya uygun, doğrulanmış maç bulunamadı."
    lines = []
    ordered = sorted(run.rows, key=lambda m: (m.kickoff is None, m.kickoff, m.opposition))
    for match in ordered:
        home, away = match.opposition
        local = match.kickoff.astimezone(ISTANBUL) if match.kickoff else None
        day = local.date() if local else run.day
        clock = local.strftime("%H:%M") if local else "saat belirsiz"
        if match.fixture in run.audit:
            finding = "Maç önü kaydı denetimden geçmedi."
        else:
            finding = football_result(match)
            counts = expected_counts(match)
            additions = [
                f"{title} {decimal(counts[key])}"
                for key, title in (
                    ("corners", "Korner"),
                    ("yellow_cards", "Sarı kart"),
                    ("red_cards", "Kırmızı kart"),
                )
                if key in counts
            ]
            if additions:
                finding += " · Araştırma ortalamaları " + " · ".join(additions)
        lines.append(f"{day:%d.%m.%Y} | {clock} | {home} – {away} | {finding}")
    return "\n".join(lines)
