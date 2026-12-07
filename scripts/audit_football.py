"""Record a local, versioned audit of actual football data and historical experiments."""

import argparse
import json
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from agentcore.domains.football.daily.advanced import Example, evaluate, sample
from agentcore.domains.football.research.goal_audit import study
from agentcore.domains.football.research.hypotheses import study_hypotheses
from agentcore.domains.football.research.inventory import inventory
from agentcore.domains.football.research.service import Request
from agentcore.local.cli import local_settings
from agentcore.local.service import database_for, football_for


def main(output: Path) -> None:
    began = monotonic()
    now = datetime.now(UTC)
    settings = local_settings()
    engine = database_for(settings)
    football = football_for(settings, engine)
    if football is None:
        raise ValueError("The football domain is disabled")
    groups = football.research.rows(Request(), now)
    report = inventory(football, groups, now)
    inputs = sample(football, as_of=now, groups=groups)
    report["count_archive"] = {}
    for category, rows in inputs.items():
        leagues: dict[str, list[Example]] = defaultdict(list)
        for row in rows:
            leagues[row.league].append(row)
        report["count_archive"][category] = {
            "overall": evaluate(rows),
            "per_competition": {key: evaluate(leagues[key]) for key in groups},
        }
    report["historical_hypotheses"] = study_hypotheses(football, groups, now)
    # Use the same cached, chronological experiment as the existing monthly workflow.
    report["goal_archive"] = study(football.research.store, groups, football.current)
    report["elapsed_seconds"] = round(monotonic() - began, 3)
    with football.repository.sessions.begin() as db:
        football.research.store.put(
            db, f"data-audit:{now.isoformat()}", "data_utilization_audit", report, now
        )
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, output)
    print(
        f"Recorded {report['canonical_fixtures']} canonical fixtures "
        f"in {report['elapsed_seconds']} s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".agentcore/football-data-audit.json"))
    main(parser.parse_args().output)
