from datetime import date, timedelta
from types import SimpleNamespace

from agentcore.domains.football.research.error_study import Fold, trial


def test_reference_is_selected_by_validation_even_when_test_results_change():
    start = date(2025, 1, 1)
    fold = Fold(
        selection_from=start + timedelta(days=30),
        test_from=start + timedelta(days=40),
        end_exclusive=start + timedelta(days=55),
    )

    def fixture(league, day, total):
        return SimpleNamespace(
            fixture=SimpleNamespace(
                competition=league, source_date=start + timedelta(days=day), season="2025"
            ),
            feature=SimpleNamespace(fixture=f"{league}:{day}", measures={}),
            targets={"shots": total},
        )

    training = [fixture("own", day, 13) for day in range(40)] + [
        fixture("other", day, 25) for day in range(30)
    ]
    for held_out_total in (13, 25):
        rows = training + [fixture("own", day, held_out_total) for day in range(40, 55)]
        study = trial(rows, "own", "shots", [fold], 18)
        assert study["windows"][0]["validation_reference"] == "competition_poisson"
        assert study["results"]["competition_poisson"]["validation_reference_loss_delta"] == 0
        assert study["results"]["historical_context"]["decision"] != "supported"
