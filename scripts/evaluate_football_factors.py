"""Measure the controlled multi-factor challengers using the local research database."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from agentcore.domains.football.research.challenger import study
from agentcore.domains.football.research.service import Request
from agentcore.local.cli import local_settings
from agentcore.local.control import replace_private
from agentcore.local.service import database_for, football_for


def main(path: Path) -> None:
    settings = local_settings()
    football = football_for(settings, database_for(settings))
    if football is None:
        raise ValueError("Football research is disabled")
    now = datetime.now(UTC)
    fixtures = football.research.rows(Request(), now)
    result = study(football, fixtures, now)
    replace_private(path, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    print(
        f"Evaluated {metrics['fixtures']} matched fixtures in {result['elapsed_seconds']} seconds"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(".agentcore/football-factors-study.json")
    )
    main(parser.parse_args().output)
