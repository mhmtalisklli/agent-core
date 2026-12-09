"""StatPal-only trial authorization, redacted HTTP receipts and transfer metering."""

import gzip
import http.client
import io
import json
import re
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Literal
from urllib.parse import urlencode
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AwareDatetime,
    Field,
    SecretStr,
    TypeAdapter,
    field_validator,
    model_validator,
)
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import UsageRow
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.security.secret_files import read_private_bytes, read_private_key

PROVIDER = "statpal"
KEY_PATH = Path(".agentcore/football-keys/statpal")
TRIAL_PATH = Path(".agentcore/task020/verified-trial.json")
LOCAL_CUTOFF_PATH = Path(".agentcore/task020/local-cutoff.json")
STOP_BUFFER = timedelta(minutes=15)
WIRE_LIMIT = 4_000_000
DECODED_LIMIT = 24_000_000
PROBE_LIMIT = 80
PROBE_BYTES = 100_000_000
HTTP_KIND = "statpal_http"
type FactKind = Literal["observed", "estimate", "interpretation"]


class Trial(Contract):
    expires_at: AwareDatetime | None = None
    local_until: AwareDatetime | None = None
    verified_at: AwareDatetime
    evidence_reference: str = Field(min_length=4, max_length=200)
    key_binding: str = Field(pattern=r"^[a-f0-9]{64}$")
    request_limit: int = Field(gt=0, le=300_000)
    bandwidth_bytes: int = Field(gt=0, le=12_000_000_000)
    reset_timezone: str
    renewal: Literal["off", "provider_automatic", "unknown"] = "unknown"
    no_request_charges: bool
    request_charges_authorized: bool = False
    automated_access: bool = False
    local_storage: bool = False
    training: bool = False
    training_existing_archive: bool = False
    raw_retention: Literal["unverified", "during_trial", "ongoing"] = "unverified"
    retain_derived_features: bool = False
    retain_derived_models: bool = False
    independent_upstream_verified: bool = False

    @field_validator("reset_timezone")
    @classmethod
    def valid_timezone(cls, name: str) -> str:
        try:
            ZoneInfo(name)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("Expected the provider's verified quota timezone") from None
        return name

    @model_validator(mode="after")
    def coherent_rights(self) -> "Trial":
        if self.verified_at >= self.end_at():
            raise ValueError("Verification must precede the configured stop")
        if self.request_charges_authorized and self.local_until is None:
            raise ValueError("Authorization for request charges requires a local end date")
        if self.training and not self.local_storage:
            raise ValueError("Training requires local storage rights")
        if self.training_existing_archive and (
            not self.training or self.raw_retention != "during_trial"
        ):
            raise ValueError("Existing archive training requires training rights for this trial")
        return self

    def end_at(self) -> datetime:
        deadlines = [stamp for stamp in (self.expires_at, self.local_until) if stamp is not None]
        if not deadlines:
            raise ValueError("Expected a verified expiry or a separately specified local cutoff")
        return min(deadlines)

    def stop_at(self) -> datetime:
        return self.end_at() - STOP_BUFFER

    def costs_allowed(self) -> bool:
        return self.no_request_charges or self.request_charges_authorized

    def admission(self, now: datetime) -> str:
        if not self.verified_at <= now < self.stop_at():
            return "trial_window_closed"
        if not self.costs_allowed():
            return "request_cost_unverified"
        if (
            not self.automated_access
            or not self.local_storage
            or self.raw_retention == "unverified"
        ):
            return "storage_permission_pending"
        return "ready"


def key_binding(credential: SecretStr) -> str:
    return sha256(("statpal:" + credential.get_secret_value()).encode("ascii")).hexdigest()


def local_cutoff() -> datetime | None:
    try:
        return TypeAdapter(AwareDatetime).validate_json(read_private_bytes(LOCAL_CUTOFF_PATH, 256))
    except (OSError, ValueError):
        return None


def trial_for(credential: SecretStr, path: Path = TRIAL_PATH) -> Trial | None:
    try:
        trial = Trial.model_validate_json(read_private_bytes(path, 10_000))
    except (OSError, ValueError):
        return None
    if not compare_digest(trial.key_binding, key_binding(credential)):
        return None
    cutoff = local_cutoff()
    if cutoff and (trial.local_until is None or cutoff < trial.local_until):
        return trial.model_copy(update={"local_until": cutoff})
    return trial


@dataclass(frozen=True)
class Endpoint:
    path: str
    query: tuple[str, ...] = ()
    max_bytes: int = WIRE_LIMIT

    def render(self, values: dict[str, str]) -> tuple[str, dict[str, str]]:
        params = {name: value for name, value in values.items() if name in self.query}
        fields = {name: value for name, value in values.items() if name not in self.query}
        expected = set(re.findall(r"{(\w+)}", self.path))
        if set(fields) != expected or any(
            not re.fullmatch(r"[0-9]{1,16}", s) for s in fields.values()
        ):
            raise ProviderFault("statpal_invalid_scope")
        for name, value in params.items():
            if not re.fullmatch(QUERY_FORMATS[name], value):
                raise ProviderFault("statpal_invalid_query")
        return self.path.format(**fields), params


QUERY_FORMATS = {
    "season": r"(?:19|20)\d{2}(?:-(?:19|20)\d{2})?",
    "date": r"\d{2}\.\d{2}\.(?:19|20)\d{2}",
    "offset": r"-?[0-7]",
    "match_id": r"[0-9]{1,16}",
    "team1_id": r"[0-9]{1,16}",
    "team2_id": r"[0-9]{1,16}",
}
V2 = "/api/v2/soccer"
ENDPOINTS = {
    "usage": Endpoint("/api/user-request-count", max_bytes=8_000),
    "leagues": Endpoint(f"{V2}/leagues", max_bytes=600_000),
    "seasons": Endpoint(f"{V2}/leagues/seasons", max_bytes=1_000_000),
    "v1_live": Endpoint("/api/v1/soccer/livescores"),
    "live": Endpoint(f"{V2}/matches/live"),
    "daily": Endpoint(f"{V2}/matches/daily", ("offset",)),
    "fixtures": Endpoint(V2 + "/leagues/{league}/matches", ("season",)),
    "stats": Endpoint(V2 + "/leagues/{league}/matches/stats", ("date",)),
    "standings": Endpoint(V2 + "/leagues/{league}/standings", ("season",)),
    "league_stats": Endpoint(V2 + "/leagues/{league}/stats"),
    "head_to_head": Endpoint(f"{V2}/head-to-head", ("team1_id", "team2_id")),
    "availability": Endpoint(f"{V2}/injuries-suspensions"),
    "team": Endpoint(V2 + "/teams/{entity}"),
    "player": Endpoint(V2 + "/players/{entity}"),
    "coach": Endpoint(V2 + "/coaches/{entity}"),
    "lineups": Endpoint(f"{V2}/team-lineups", ("match_id",)),
    "weather": Endpoint(f"{V2}/weather-forecast", ("match_id",)),
    "storylines": Endpoint(f"{V2}/live-storylines", ("match_id",)),
}


@dataclass
class Response:
    status: int | None = None
    body: bytes = b""
    encoding: str = "identity"
    retry_after: str | None = None


class StatPalClient:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        key: SecretStr,
        *,
        trial: Trial | None = None,
        transport: Callable[[str, dict[str, str], int], Response] | None = None,
    ) -> None:
        if trial and not compare_digest(trial.key_binding, key_binding(key)):
            raise ProviderFault("statpal_trial_key_mismatch")
        self.sessions, self.key, self.trial = sessions, key, trial
        self.transport = transport or secure_get
        self._ledger_lock = Lock()

    def _reserve(
        self, now: datetime, scope: str, endpoint: Endpoint, *, probe: bool
    ) -> tuple[str, date]:
        trial = self.trial
        if not probe and (trial is None or trial.admission(now) != "ready"):
            raise ProviderFault(trial.admission(now) if trial else "statpal_trial_unverified")
        if trial and (now >= trial.stop_at() or not trial.costs_allowed()):
            raise ProviderFault("statpal_trial_or_cost_limit")
        day = now.astimezone(ZoneInfo(trial.reset_timezone)).date() if trial else now.date()
        limit = trial.request_limit if trial else PROBE_LIMIT
        cap = trial.bandwidth_bytes if trial else PROBE_BYTES
        key = f"statpal-attempt:{uuid4().hex}"
        held = endpoint.max_bytes + 1
        # Reserve and settle are serialized in PostgreSQL. Wait here before taking a connection.
        with self._ledger_lock, self.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790423)"))
            cooldown = db.scalar(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == HTTP_KIND, ResearchRow.data["retry_at"].astext.is_not(None)
                )
                .order_by(ResearchRow.created_at.desc())
                .limit(1)
            )
            if cooldown and datetime.fromisoformat(str(cooldown.data["retry_at"])) > now:
                raise ProviderFault("statpal_rate_limited")
            row = db.get(UsageRow, (PROVIDER, day))
            if row is None:
                row = UsageRow(
                    provider=PROVIDER,
                    day=day,
                    last_at=now,
                    requests=0,
                    received_bytes=0,
                    held_bytes=0,
                )
                db.add(row)
            if row.requests >= limit:
                raise ProviderFault("statpal_request_limit")
            if row.received_bytes + row.held_bytes + held > cap:
                raise ProviderFault("statpal_transfer_limit")
            row.requests += 1
            row.held_bytes += held
            row.last_at = now
            ResearchStore.put(
                db,
                key,
                "statpal_dispatched",
                {
                    "scope": scope,
                    "max_wire_bytes": held,
                    "probe": probe,
                    "quota_day": day.isoformat(),
                },
                now,
            )
        return key, day

    def fetch(self, scope: str, values: dict[str, str], *, probe: bool = False) -> dict[str, Any]:
        endpoint = ENDPOINTS[scope]
        path, params = endpoint.render(values)
        attempt, day = self._reserve(datetime.now(UTC), scope, endpoint, probe=probe)
        started = monotonic()
        response = Response()
        receipt: Payload = {
            "scope": scope,
            "probe": probe,
            "outcome": "statpal_transport_error",
            "quota_day": day.isoformat(),
        }
        try:
            response = self.transport(
                path, params | {"access_key": self.key.get_secret_value()}, endpoint.max_bytes
            )
            if response.status == 429:
                receipt["retry_at"] = retry_time(
                    response.retry_after, datetime.now(UTC)
                ).isoformat()
                raise ProviderFault("statpal_rate_limited")
            if len(response.body) > endpoint.max_bytes:
                raise ProviderFault("statpal_wire_limit")
            if response.status != 200:
                raise ProviderFault(f"statpal_http_{response.status}")
            payload = decode(response)
            receipt["outcome"] = "observed"
            if scope == "usage":
                payload = {
                    name: payload[name]
                    for name in ("current_date", "request_count")
                    if name in payload
                }
                if type(payload.get("request_count")) is int:
                    receipt["provider_requests"] = payload["request_count"]
                provider_day = payload.get("current_date")
                if isinstance(provider_day, str) and re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}", provider_day
                ):
                    receipt["provider_day"] = provider_day
            return payload
        except ProviderFault as error:
            receipt["outcome"] = str(error)
            raise
        except (OSError, http.client.HTTPException):
            raise ProviderFault("statpal_transport_error") from None
        finally:
            receipt.update(
                http_status=response.status,
                wire_bytes=len(response.body),
                encoding=response.encoding
                if response.encoding in {"identity", "gzip"}
                else "other",
                elapsed_ms=round((monotonic() - started) * 1_000),
            )
            self._settle(attempt, day, endpoint.max_bytes + 1, receipt)

    def _settle(self, attempt: str, day: date, held: int, receipt: Payload) -> None:
        with self._ledger_lock, self.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790423)"))
            key = f"{attempt}:receipt"
            if db.get(ResearchRow, key):
                return
            row = db.get(UsageRow, (PROVIDER, day))
            if row is None:
                raise RuntimeError("StatPal transfer reservation is missing")
            row.held_bytes -= held
            row.received_bytes += int(str(receipt["wire_bytes"]))
            ResearchStore.put(db, key, HTTP_KIND, receipt, datetime.now(UTC))


def secure_get(path: str, params: dict[str, str], maximum: int) -> Response:
    # Query authentication stays off URL logs. Redirects are never followed.
    connection = http.client.HTTPSConnection("statpal.io", timeout=10)
    try:
        connection.request(
            "GET",
            f"{path}?{urlencode(params)}",
            headers={"Accept": "application/json", "Accept-Encoding": "gzip"},
        )
        reply = connection.getresponse()
        body = bytearray()
        while len(body) <= maximum:
            try:
                chunk = reply.read(min(65_536, maximum + 1 - len(body)))
            except http.client.IncompleteRead as error:
                body.extend(error.partial)
                return Response(None, bytes(body))
            except OSError:
                return Response(None, bytes(body))
            if not chunk:
                break
            body.extend(chunk)
        return Response(
            reply.status,
            bytes(body),
            reply.getheader("Content-Encoding", "identity").lower(),
            reply.getheader("Retry-After"),
        )
    finally:
        connection.close()


def retry_time(header: str | None, now: datetime) -> datetime:
    if header and re.fullmatch(r"[0-9]{1,9}", header):
        return now + timedelta(seconds=max(1, int(header)))
    if header:
        try:
            parsed = parsedate_to_datetime(header)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if parsed.tzinfo:
                return max(parsed, now + timedelta(seconds=1))
    return now + timedelta(minutes=1)


def decode(response: Response) -> dict[str, Any]:
    try:
        if response.encoding == "gzip":
            with gzip.GzipFile(fileobj=io.BytesIO(response.body)) as stream:
                raw = stream.read(DECODED_LIMIT + 1)
        elif response.encoding == "identity":
            raw = response.body
        else:
            raise ProviderFault("statpal_unsupported_encoding")
        if len(raw) > DECODED_LIMIT:
            raise ProviderFault("statpal_decoded_limit")
        value = json.loads(raw)
    except ProviderFault:
        raise
    except (ValueError, OSError, EOFError, zlib.error):
        raise ProviderFault("statpal_invalid_payload") from None
    if not isinstance(value, dict) or value.get("error"):
        raise ProviderFault("statpal_invalid_payload")
    return value


def client_for(sessions: sessionmaker[Session]) -> StatPalClient:
    try:
        key = read_private_key(KEY_PATH)
    except ValueError:
        raise ProviderFault("statpal_key_unavailable") from None
    return StatPalClient(sessions, key, trial=trial_for(key))
