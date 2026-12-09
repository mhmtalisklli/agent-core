"""Season bounds for StatPal. Other football archives use their existing policy."""

import re
from dataclasses import dataclass
from datetime import date

DEFAULT_FIRST_SEASON = "2020-2021"


def season_year(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"((?:19|20)\d{2})[-/](\d{2}|(?:19|20)\d{2})", value.strip())
    if not match:
        return None
    start = int(match[1])
    end = int(match[2])
    if end == (start + 1 if len(match[2]) == 4 else (start + 1) % 100):
        return start
    return None


def native_season(year: int) -> str:
    return f"{year}-{year + 1}"


def canonical_season(value: object) -> str | None:
    year = season_year(value)
    return f"{year}-{(year + 1) % 100:02d}" if year is not None else None


@dataclass(frozen=True)
class SeasonScope:
    first: int
    current: int

    @classmethod
    def from_config(cls, first: object, current: object) -> "SeasonScope":
        first_year, current_year = season_year(first), season_year(current)
        if first_year is None or current_year is None or first_year > current_year:
            raise ValueError("Invalid StatPal season bounds")
        return cls(first_year, current_year)

    @property
    def seasons(self) -> tuple[str, ...]:
        return tuple(native_season(year) for year in range(self.first, self.current + 1))

    @property
    def first_day(self) -> date:
        return date(self.first, 7, 1)

    def contains(self, value: object) -> bool:
        year = season_year(value)
        return year is not None and self.first <= year <= self.current
