"""Summarize stored pre-match evidence for the owner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from agentcore.domains.football.daily.count_lifecycle import TITLES
from agentcore.domains.football.daily.math import expected_goals, goal_threshold
from agentcore.domains.football.daily.scenarios import render_scenarios

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch, DailyRun

ISTANBUL = ZoneInfo("Europe/Istanbul")


def decimal(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def percent(value: float) -> str:
    return f"%{decimal(value * 100, 1)}"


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
        "gerçek fikstürlerle maç öncesi deneme"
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
        p = match.probabilities
        if p:
            win, draw, loss = p["result"]
            expected = [
                sum(i * value for i, value in enumerate(p[key]))
                for key in ("home_goals", "away_goals")
            ]
            goals = "–".join(decimal(value) for value in expected)
            lines.append(
                f"Ev {percent(win)} · Beraberlik {percent(draw)} · Dep. {percent(loss)}"
                f" · Beklenen gol {goals}"
            )
            lines.append(context_line(match))
        else:
            reasons = {
                "preparation_unverified": "veri hazırlığı doğrulanamadı",
                "conflicting_model_evidence": "model girdilerinde çözülmemiş kaynak çelişkisi var",
                "late_run": "maç başlangıcından önce kayıt oluşturulamadı",
                "insufficient_history": "maç geçmişi yetersiz",
                "cup_regulation_unreviewed": "organizasyon aşaması için yöntem doğrulanmadı",
            }
            reason = reasons.get(match.abstention or "", "başlama bilgisi doğrulanamadı")
            lines.append(f"Olasılık yayımlanmadı: {reason}.")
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
    lines.extend(
        (
            "",
            "Araştırma kalitesi: sınırlı. Poisson temeli, takımların gol sayılarını bağımsız "
            "varsayar. Skorun oyunu nasıl değiştirdiğini veya maç günü bağlamını "
            "doğrudan hesaba katmaz."
            " Denetim, kayıt ve hesap kontrollerinin geçtiğini gösterir.",
        )
    )
    if any(row.probabilities for row in run.rows) and all(
        max(row.probabilities["result"]) < 0.5 for row in run.rows if row.probabilities
    ):
        lines.append("Hiçbir maçta tek bir sonuç %50’ye ulaşmıyor.")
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


def digest(run: DailyRun, *, max_matches: int = 8) -> str:
    """One owner-facing message from audited rows, with no raw distributions."""
    day = run.start.astimezone(ISTANBUL).strftime("%d.%m.%Y")
    lines = [f"Maç öncesi araştırma · {day} · İstanbul saati"]
    if not run.rows:
        return lines[0] + "\nBu zaman aralığında tahmine uygun, doğrulanmış maç bulunamadı."
    ordered = sorted(run.rows, key=lambda match: (match.kickoff is None, match.kickoff))
    predicted = [match for match in ordered if match.probabilities]
    withheld = len(ordered) - len(predicted)
    for match in ordered[:max_matches]:
        home, away = match.opposition
        local = match.kickoff.astimezone(ISTANBUL) if match.kickoff else None
        start = local.strftime("%d.%m %H:%M") if local else ""
        prefix = f"• {home} – {away}" + (f" ({start})" if start else "")
        if not match.probabilities:
            lines.append(f"{prefix} — Sonuç çıkarmak için veri yetersiz.")
            continue
        p = match.probabilities["result"]
        ranks = sorted(range(3), key=p.__getitem__, reverse=True)
        leader, runner = ranks[:2]
        if p[leader] - p[runner] < 0.05:
            lines.append(f"{prefix} — Dengeli maç. Belirgin favori yok.")
        else:
            label = (f"{home} galibiyeti", "Beraberlik", f"{away} galibiyeti")[leader]
            direction = "hafif önde" if p[leader] < 0.5 else "öne çıkıyor"
            lines.append(f"{prefix} — {label} {direction} ({percent(p[leader])}).")
        home_goals = decimal(expected_goals(match.probabilities["home_goals"]))
        away_goals = decimal(expected_goals(match.probabilities["away_goals"]))
        three_goals = percent(goal_threshold(match.probabilities["total_goals"], 3)[1])
        both = percent(match.probabilities["both_score"][1])
        lines.append(
            f"  Gol beklentisi {home_goals}–{away_goals}. En az 3 gol {three_goals}. "
            f"İki takımın da gol atması {both}."
        )
        active = [
            f"{TITLES[item.category]} {decimal(item.mean, 1)}"
            for item in match.count_forecasts
            if item.active
        ]
        if active:
            lines.append("  Beklenen toplamlar · " + " · ".join(active) + ".")
    if len(ordered) > max_matches:
        lines.append(f"Kalan {len(ordered) - max_matches} maç ayrıntılı raporda.")
    if withheld or run.audit:
        lines.append(
            f"Veri yetersizliği veya denetim nedeniyle {withheld + len(run.audit)} maçta "
            "olasılık yayımlanmadı."
        )
    if predicted and any(
        not any(
            fact.factor == "starting_lineups" and fact.status == "verified"
            for fact in match.factors
        )
        for match in predicted
    ):
        lines.append("Bazı ilk 11’ler belirsiz. Gol tahminleri geçmiş maçlardan hesaplandı.")
    if predicted and not any(item.active for match in predicted for item in match.count_forecasts):
        lines.append("Korner, kart, şut ve ilk yarı için doğrulanmış tahmin bulunmuyor.")
    return "\n".join(lines)
