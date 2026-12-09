"""Reproducible synthetic falsification sample safe to share with the reviewer."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agentcore.domains.football.research.unified_model import TrainingRow, calibrate, train_model
from agentcore.domains.football.research.unified_study import (
    ScoreCard,
    plain_forecast,
    probabilities,
)
from agentcore.local.control import replace_private


def main() -> None:
    rng = np.random.default_rng(2107)
    rows = []
    for index in range(480):
        signal = float(rng.normal())
        tempo = float(rng.gamma(5, 0.2))
        home = int(rng.poisson(np.exp(0.35 + 0.34 * signal) * tempo))
        away = int(rng.poisson(np.exp(0.03 - 0.28 * signal) * tempo))
        hshots, ashots = rng.poisson([16 * tempo, 12 * tempo]).tolist()
        row = TrainingRow(
            f"synthetic-{index}",
            date(2020, 1, 1) + timedelta(days=index // 4),
            f"fixture-group-{index % 3}",
            {"home.form": signal, "away.form": -signal},
            {
                "home_goals": home,
                "away_goals": away,
                "home_shots": hshots,
                "away_shots": ashots,
                "home_shots_on_target": int(rng.binomial(hshots, 0.39)),
                "away_shots_on_target": int(rng.binomial(ashots, 0.32)),
                "home_corners": int(rng.poisson(5 * tempo)),
                "away_corners": int(rng.poisson(4 * tempo)),
                "first_half_home_goals": int(rng.binomial(home, 0.40)),
                "first_half_away_goals": int(rng.binomial(away, 0.42)),
                "yellow_cards": int(rng.poisson(4 * tempo)),
                "red_cards": int(rng.poisson(0.16)),
            },
            (1.45, 1.08),
        )
        rows.append(row)
    trial = calibrate(train_model(rows[:240], rows[240:320]), rows[320:380])
    actual, baseline = ScoreCard(), ScoreCard()
    errors, labels = 0, set()
    for row in rows[380:]:
        full, bad = probabilities(trial, row)
        home, away = row.targets["home_goals"], row.targets["away_goals"]
        outcome_id = 0 if home > away else 1 if home == away else 2
        actual.add("result", outcome_id, full["result"])
        baseline.add("result", outcome_id, plain_forecast(row, trial, None)["result"])
        errors += bad
        labels.update(full)
    summary = {
        "fixtures": len(rows),
        "test": actual.n,
        "categories": len(labels),
        "constrained_draws": actual.n * 1024,
        "violations": errors,
        "joint_log_loss": actual.log_loss / actual.n,
        "baseline_log_loss": baseline.log_loss / baseline.n,
    }
    replace_private(
        Path(".agentcore/task021/premium/synthetic-results.json"), json.dumps(summary).encode()
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
