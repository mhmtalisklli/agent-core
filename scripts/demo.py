"""Submit a demo run and print its persisted result or approval identifier."""

import argparse
import json
import time
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from agentcore.settings import Settings

RUNS = "/api/v1/workflows/runs"
APPROVALS = "/api/v1/approvals"


def poll(client: httpx.Client, run_id: str) -> dict:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        response = client.get(f"{RUNS}/{run_id}")
        response.raise_for_status()
        run = response.json()
        if run["status"] not in {"queued", "running"}:
            return run
        time.sleep(0.1)
    raise SystemExit("Timed out waiting for the run")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workflow", choices=["deterministic", "approval", "document"])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--decide", nargs=2, metavar=("RUN_ID", "APPROVAL_ID"))
    args = parser.parse_args()
    target = urlsplit(args.url)
    if target.scheme != "http" or target.hostname != "127.0.0.1" or target.username is not None:
        parser.error("Use a loopback URL such as http://127.0.0.1:8000")
    settings = Settings()
    with httpx.Client(
        base_url=args.url,
        headers={"Authorization": f"Bearer {settings.operator_token.get_secret_value()}"},
        trust_env=False,
    ) as client:
        if args.decide:
            run_id, approval_id = args.decide
            pending = client.get(f"{APPROVALS}/pending")
            pending.raise_for_status()
            if not any(
                item["id"] == approval_id and item["run_id"] == run_id for item in pending.json()
            ):
                raise SystemExit("Pending approval is not associated with this run")
            response = client.post(f"{APPROVALS}/{approval_id}/decision", json={"approved": True})
            response.raise_for_status()
            if response.json()["run_id"] != run_id:
                raise SystemExit("Approval is associated with another run")
        else:
            response = client.post(
                RUNS,
                json={
                    "workflow_id": args.workflow,
                    "input": (
                        {"text": "Alpha   beta alpha"}
                        if args.workflow == "document"
                        else {"values": [1, 2, 4]}
                    ),
                    "idempotency_key": str(uuid4()),
                },
            )
            response.raise_for_status()
            run_id = response.json()["id"]
        run = poll(client, run_id)
        summary = {key: run[key] for key in ("id", "status", "output", "error_code", "updated_at")}
        if run["status"] == "waiting_for_approval":
            response = client.get(f"{APPROVALS}/pending")
            response.raise_for_status()
            summary["approval_id"] = next(
                item["id"] for item in response.json() if item["run_id"] == run_id
            )
        response = client.get(f"{RUNS}/{run_id}/attempts")
        response.raise_for_status()
        summary["attempts"] = [item["agent_id"] for item in response.json()]
        print(json.dumps(summary))
        if run["status"] in {"failed", "rejected"}:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
