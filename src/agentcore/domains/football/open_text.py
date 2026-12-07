"""Parse the reviewed OpenFootball TXT exports without inferring timezones."""

import re
from datetime import date, datetime

from agentcore.domains.football.contracts import (
    Competition,
    Fixture,
    MatchResult,
    SourceObservation,
)

MONTHS = {
    value: i
    for i, value in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), start=1)
}
DAY = re.compile(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) ([A-Z][a-z]{2}) (\d{1,2})(?: (\d{4}))?")
SCORE = re.compile(r"(.+?)\s+(\d{1,2})-(\d{1,2})(?:\s+\((\d{1,2})-(\d{1,2})\))?\s+(.+)")
CUP = re.compile(r"(.+?\([A-Z]{3}\))\s+v\s+(.+?\([A-Z]{3}\))(?:\s+(\d{1,2})-(\d{1,2})(.*))?")


def parse_text(
    body: str, competition: Competition, season: str, url: str, now: datetime
) -> list[Fixture]:
    from agentcore.domains.football.providers import ProviderFault, team

    day: date | None = None
    stage: str | None = None
    start_year = int(season[:4])
    matches = []
    expected = re.search(r"^# Matches\s+(\d+)", body, re.MULTILINE)
    if expected is None or not 1 <= int(expected[1]) <= 800:
        raise ProviderFault("invalid_text_manifest")
    cup = competition.id.startswith("uefa_")
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("▪"):
            stage = line[1:].strip()
            continue
        if dated := DAY.fullmatch(line):
            month = MONTHS.get(dated[1])
            if month is None:
                raise ProviderFault("invalid_text_month")
            year = int(dated[3]) if dated[3] else start_year + (month < 7)
            day = date(year, month, int(dated[2]))
            continue
        if not line or line[0] in "#=(" or day is None:
            continue
        line = re.sub(r"^\d\d:\d\d\s+", "", line)
        result = None
        if cup:
            candidate = CUP.fullmatch(line)
            if not candidate:
                continue
            home, away = team(candidate[1]), team(candidate[2])
            if candidate[3]:
                tail = candidate[5] or ""
                # Preserve the played score when a shootout is reported separately.
                played = re.match(r"\s+pen\.\s+(\d+)-(\d+)\s+a\.e\.t\.", tail)
                if "pen." in tail and not played:
                    raise ProviderFault("ambiguous_shootout_score")
                result = MatchResult(
                    home=int(played[1]) if played else int(candidate[3]),
                    away=int(played[2]) if played else int(candidate[4]),
                )
        elif scored := SCORE.fullmatch(line):
            home, away = team(scored[1]), team(scored[6])
            result = MatchResult(
                home=int(scored[2]),
                away=int(scored[3]),
                half_time=(int(scored[4]), int(scored[5])) if scored[4] else None,
            )
        elif " v " in line:
            left, _, right = line.partition(" v ")
            home, away = team(left), team(right)
        else:
            continue
        matches.append(
            Fixture(
                competition=competition.id,
                season=season,
                home=home,
                away=away,
                source_date=day,
                stage=stage if cup else None,
                status="finished" if result else "listed",
                result=result,
                source=SourceObservation(
                    provider="openfootball",
                    source_id=f"{stage or ''}:{home.id}:{away.id}",
                    url=url,
                    retrieved_at=now,
                ),
            )
        )
    if len(matches) != int(expected[1]):
        raise ProviderFault(f"text_manifest_count_mismatch_{len(matches)}_{expected[1]}")
    return matches
