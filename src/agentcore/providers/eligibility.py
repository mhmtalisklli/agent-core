"""Local, key-bound attestation for reviewed free-tier model IDs."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, SecretStr

from agentcore.contracts import Contract
from agentcore.local.control import private_open, replace_private
from agentcore.security.secret_files import read_private_key

FREE_MODELS = {
    "gemini": frozenset({"gemini-3.8-flash", "gemini-3.5-flash-lite"}),
    "groq": frozenset({"openai/gpt-oss-20b"}),
}


class Eligibility(StrEnum):
    API_VERIFIED = "API_VERIFIED"
    OWNER_VERIFIED = "OWNER_VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    EXPIRED = "EXPIRED"
    REVOKED = "REVOKED"


class Verification(Contract):
    method: Literal["OWNER_VERIFIED"] = "OWNER_VERIFIED"
    provider: str
    credential_fingerprint: str
    account_scope: str
    verified_at: AwareDatetime
    expires_at: AwareDatetime
    revoked: bool = False


def fingerprint(key: SecretStr) -> str:
    return sha256(key.get_secret_value().encode("ascii")).hexdigest()


def storage(key_file: Path) -> Path:
    return key_file.with_name(f"{key_file.name}.verification.json")


def scope_for(provider: str, key_file: Path) -> str:
    return f"{provider}:{key_file.resolve()}"


def save_attestation(provider: str, key_file: Path) -> Verification:
    if provider not in FREE_MODELS:
        raise ValueError("Provider has no owner-attested free models")
    key = read_private_key(key_file)
    now = datetime.now(UTC)
    record = Verification(
        provider=provider,
        credential_fingerprint=fingerprint(key),
        account_scope=scope_for(provider, key_file),
        verified_at=now,
        expires_at=now + timedelta(days=30),
    )
    replace_private(storage(key_file), record.model_dump_json().encode())
    return record


def read_attestation(key_file: Path) -> Verification | None:
    import os

    try:
        with private_open(storage(key_file), os.O_RDONLY, "rb") as stream:
            return Verification.model_validate_json(stream.read(4096))
    except (OSError, ValueError):
        return None


def status(
    provider: str, key_file: Path, key: SecretStr, now: datetime | None = None
) -> Eligibility:
    attestation = read_attestation(key_file)
    if (
        attestation is None
        or attestation.provider != provider
        or attestation.credential_fingerprint != fingerprint(key)
        or attestation.account_scope != scope_for(provider, key_file)
    ):
        return Eligibility.UNVERIFIED
    if attestation.revoked:
        return Eligibility.REVOKED
    when = now or datetime.now(UTC)
    if when < attestation.verified_at or when >= attestation.expires_at:
        return Eligibility.EXPIRED
    if attestation.expires_at - attestation.verified_at > timedelta(days=30):
        return Eligibility.UNVERIFIED
    return Eligibility.OWNER_VERIFIED


def revoke_attestation(key_file: Path) -> None:
    attestation = read_attestation(key_file)
    if attestation is not None:
        replace_private(
            storage(key_file),
            attestation.model_copy(update={"revoked": True}).model_dump_json().encode(),
        )
