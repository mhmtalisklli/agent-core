from datetime import UTC, date, datetime, timedelta

from agentcore.domains.football.research.temporal_counts import Count, study
from agentcore.domains.football.statpal_acquisition import Work, acquisition_plan, normalize
from agentcore.domains.football.statpal_catalog import TARGETS, Catalog, League
from agentcore.domains.football.statpal_index import index_observation
from agentcore.domains.football.statpal_scope import SeasonScope

NOW = datetime(2026, 12, 9, 10, tzinfo=UTC)
SEASONS = SeasonScope.from_config("2020-2021", "2026-27")


def test_plan_covers_seven_seasons_of_each_league_and_excludes_ambiguous_years():
    advertised = ("2019-2020", "2021", "2027-2028", *SEASONS.seasons)
    catalog = Catalog(
        checked_at=NOW,
        unresolved=(),
        leagues=tuple(
            League(
                competition=id_,
                statpal_id=str(i),
                active_season="2026-2027",
                matches=advertised,
                standings=advertised,
            )
            for i, id_ in enumerate(TARGETS, start=1)
        ),
    )
    plan = acquisition_plan(catalog, [], [], NOW, SEASONS)
    fixtures = [work for work in plan if work.scope == "fixtures"]
    assert len(fixtures) == 70
    assert [work.canonical_season for work in fixtures[:20]] == ["2026-27"] * 10 + ["2025-26"] * 10
    assert all(SEASONS.contains(work.canonical_season) for work in fixtures)
    assert not any(work.values.get("season") in advertised[:3] for work in plan)
    assert not SEASONS.contains("2021")
    assert SeasonScope.from_config("2024-2025", "2026-27").seasons == SEASONS.seasons[-3:]


def test_observed_fields_are_indexed_without_retaining_older_rows_or_predictions():
    def match(identifier, season):
        return {
            "main_id": identifier,
            "season": season,
            "date": "06.08.2020",
            "status": "FT",
            "home": {"name": "Synthetic home", "score": "0"},
            "away": {"name": "Synthetic away", "score": "0"},
            "unlisted_counts": {"defensive_actions": 0, "provider_prediction": "excluded"},
        }

    work = Work(
        "fixtures", "eng_pl", {"league": "3", "season": "2020-2021"}, 7, "archive", "2020-21"
    )
    sample = {"matches": {"match": [match("5", "2020-2021"), match("6", "2019-2020")]}}
    result = normalize(work, sample, [], {"3"}, NOW, SEASONS)
    assert [item["provider_match"] for item in result["matches"]] == ["5"]
    assert result["matches"][0]["details"]["unlisted_counts"] == {"defensive_actions": 0}
    summary = index_observation("fixtures", result)
    assert summary["fields"] == ["unlisted_counts.defensive_actions"]
    assert summary["records"]["regulation"] == ["5"]


def test_late_projected_and_mismatched_lineups_are_kept_out_of_confirmed_pre_match_context():
    work = Work("lineups", "eng_pl", {"match_id": "22"}, 1, "now", "2026-27", "abc", NOW)
    payload = {"main_id": "22", "status": "confirmed", "updated_ts": int(NOW.timestamp() * 1000)}
    assert (
        normalize(work, payload, [], set(), NOW - timedelta(minutes=1), SEASONS)["phase"]
        == "post_match"
    )
    wrong_match = payload | {"main_id": "23"}
    assert not normalize(work, wrong_match, [], set(), NOW, SEASONS)["content"]
    projected = payload | {
        "status": "projected",
        "updated_ts": int((NOW - timedelta(hours=1)).timestamp()),
    }
    assert (
        normalize(work, projected, [], set(), NOW - timedelta(minutes=1), SEASONS)["kind"]
        == "estimate"
    )


def test_presence_counters_require_usable_referee_coach_and_formation_labels():
    unavailable = {
        "referee": {"id": "0", "name": ""},
        "coaches": {"home": {"coach": {"name": "-"}}, "away": None},
        "lineups": {"home": {"formation": ""}, "away": {"formation": "0"}},
    }
    available = {
        "referee": {"name": "Synthetic referee"},
        "coaches": {"away": {"coach": {"name": "Synthetic coach"}}},
        "lineups": {"home": {"formation": "4-3-3"}},
    }
    indexed = index_observation(
        "fixtures",
        {
            "matches": [
                {"provider_match": "1", "details": unavailable},
                {"provider_match": "2", "details": available},
            ]
        },
    )
    for metric in ("referees", "coaches", "formations"):
        assert indexed["records"][metric] == ["2"]


def test_temporal_target_records_share_identical_heldout_rows_and_never_tune_on_heldout_values():
    def data(holdout_offset=0):
        rows = []
        for i in range(22):
            for j in range(16):
                when = date(2024 + i // 12, i % 12 + 1, j + 1)
                for target in ("total_goals", "corners"):
                    if target == "corners" and i < 7:
                        continue
                    rows.append(
                        Count(
                            f"{i}:{j}",
                            "eng_pl",
                            f"{when.year}-26",
                            when,
                            target,
                            (i + j) % 4 + (holdout_offset if i >= 17 else 0),
                        )
                    )
        return rows

    original = study(data(), mode="synthetic")["metrics"]
    changed = study(data(3), mode="synthetic")["metrics"]
    assert original["corners"]["heldout_start"] > original["total_goals"]["heldout_start"]
    for target, result in original.items():
        assert len({row["samples"] for row in result["heldout"].values()}) == 1
        assert result["selected_on_validation"] == changed[target]["selected_on_validation"]
        assert result["validation"] == changed[target]["validation"]
