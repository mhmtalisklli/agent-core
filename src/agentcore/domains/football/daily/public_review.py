"""Identify licensed results and read previously saved review summaries."""

from typing import Literal

from pydantic import Field, TypeAdapter, ValidationError

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture


class Emphasis(Contract):
    match: int = Field(ge=1, le=6)
    focus: Literal["form", "scoring", "sample"]
    scenario: Literal["recent_form_continues", "variation"] | None = None


class PublicSample(Contract):
    match: int
    clubs: tuple[str, str]
    home: dict[str, int]
    away: dict[str, int]


def render_review(evidence: list[PublicSample], items: list[Emphasis]) -> list[str]:
    selections = {item.match: item for item in reversed(items)}
    lines = []
    for match in evidence:
        selection = selections.get(match.match)
        if selection is None:
            continue
        home_name, away_name = match.clubs
        home, away = match.home, match.away
        if not {"matches", "wins", "goals"}.issubset(home.keys() & away.keys()):
            continue
        if selection.focus == "form":
            home_result = f"{home['wins']} galibiyet aldı" if home["wins"] else "galibiyet alamadı"
            away_result = f"{away['wins']} galibiyet aldı" if away["wins"] else "galibiyet alamadı"
            line = (
                f"{home_name}, incelenen {home['matches']} maçta {home_result}. "
                f"{away_name}, {away['matches']} maçta {away_result}."
            )
        elif selection.focus == "scoring":
            line = (
                f"{home_name}, incelenen {home['matches']} maçta {home['goals']} gol attı. "
                f"{away_name}, {away['matches']} maçta {away['goals']} gol attı."
            )
        else:
            line = (
                f"{home_name} için {home['matches']}, {away_name} için "
                f"{away['matches']} maç incelendi. "
                "Bu örneklem güçlü bir sonuç çıkarmak için küçük."
            )
        lines.append(line)
    if lines and any(item.scenario is not None for item in selections.values()):
        lines.append(
            "Geçmiş form bir karşılaştırma noktası. Kadro ve diziliş değişirse ağırlığı azalır."
        )
    return lines


def render_saved_review(data: Payload) -> list[str]:
    try:
        evidence = TypeAdapter(list[PublicSample]).validate_python(data.get("evidence"))
        items = TypeAdapter(list[Emphasis]).validate_python(data.get("focus"))
    except ValidationError:
        return []
    return render_review(evidence, items)


def public_source(item: Fixture) -> bool:
    def licensed(url: str) -> bool:
        return url.startswith(
            (
                "https://raw.githubusercontent.com/openfootball/football.json/",
                "https://raw.githubusercontent.com/openfootball/champions-league/",
                "https://raw.githubusercontent.com/openfootball/europe/",
            )
        )

    return (
        item.source.provider == "openfootball"
        and item.corroboration is None
        and licensed(item.source.url)
        and all(
            part.provider == "openfootball" and licensed(part.url)
            for key, part in item.field_sources.items()
            if key in {"result", "source_date"}
        )
    )
