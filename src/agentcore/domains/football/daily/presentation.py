"""Summarize stored pre-match evidence for the owner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from agentcore.domains.football.daily.conclusions import (
    RESULT_CODES,
    recorded_event,
    threshold_codes,
)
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
        candidate = match.comparison.challenger if match.comparison else None
        p = (
            (candidate.probabilities if candidate else {})
            if run.evidence_version >= 8
            else match.probabilities
        )
        if p:
            win, draw, loss = p["result"]
            expected = [
                sum(i * value for i, value in enumerate(p[key]))
                for key in ("home_goals", "away_goals")
            ]
            goals = "–".join(decimal(value) for value in expected)
            heading = "Deneysel · " if run.evidence_version >= 8 else ""
            lines.append(
                f"{heading}Ev {percent(win)} · Beraberlik {percent(draw)} · Dep. {percent(loss)}"
                f" · Beklenen gol {goals}"
            )
            if run.evidence_version >= 8 and match.probabilities:
                a, b, c = match.probabilities["result"]
                lines.append(
                    f"Referans · Ev {percent(a)} · Beraberlik {percent(b)} · Dep. {percent(c)}"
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
            if run.evidence_version >= 8 and match.abstention is None:
                reason = "maç öncesi çok faktörlü model kaydı yok"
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
    if run.evidence_version >= 8:
        lines.extend(
            (
                "",
                "İlk satırdaki olasılıklar deneysel araştırmaya aittir. "
                "Maç sonrası bağımsız performans takibi sürüyor.",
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
        finding = "Veri güvenilir bir sonuç için yeterli değil."
        if match.fixture not in run.audit and run.evidence_version >= 8:
            candidate = match.comparison.challenger if match.comparison else None
            if candidate:
                chances = candidate.probabilities["result"]
                index = max(range(len(chances)), key=chances.__getitem__)
                finding = f"Deneysel · {RESULT_CODES[index]} {percent(chances[index])}"
                goal_line = candidate.probabilities.get("at_least_3_goals")
                if goal_line and len(goal_line) == 2:
                    side = int(goal_line[1] >= goal_line[0])
                    goal_event = threshold_codes("MS", 3)[side]
                    finding += f" · {goal_event} {percent(goal_line[side])}"
                if chances[index] < 0.50:
                    finding += " · maç sonucu belirsiz"
            elif match.kickoff is not None:
                finding = "Deneysel tahmin için kanıt yetersiz."
        elif match.fixture not in run.audit and (event := recorded_event(match)):
            finding = f"{event[0]} · Model olasılığı {percent(event[1])}"
        elif match.kickoff is None:
            finding = "Başlama saati doğrulanamadı."
        lines.append(f"{day:%d.%m.%Y} | {clock} | {home} – {away} | {finding}")
    return "\n".join(lines)
