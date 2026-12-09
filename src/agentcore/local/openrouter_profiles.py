"""Local credential rotation and isolated OpenRouter profiles."""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import SecretStr

from agentcore.local.control import private_directory, private_open, replace_private
from agentcore.security.secret_files import read_private_key, same_key

FREE = "openrouter"
PREMIUM = "openrouter-premium"
BACKUP = "openrouter-free.backup"


@contextmanager
def profile_lock(directory: Path) -> Iterator[None]:
    private_directory(directory)
    with private_open(directory / ".openrouter.lock", os.O_RDWR | os.O_CREAT, "r+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def existing(path: Path) -> SecretStr | None:
    try:
        path.lstat()
    except FileNotFoundError:
        return None
    return read_private_key(path)


def store_profile(directory: Path, profile: str, credential: SecretStr) -> None:
    if profile not in {FREE, PREMIUM}:
        raise ValueError("Unknown OpenRouter profile")
    with profile_lock(directory):
        other = existing(directory / (FREE if profile == PREMIUM else PREMIUM))
        if other and same_key(other, credential):
            raise ValueError("OpenRouter profiles require separate keys")
        replace_private(directory / profile, credential.get_secret_value().encode("ascii"))


def migrate_funded_key(directory: Path, verified: SecretStr) -> bool:
    """Move the inspected key and report whether a protected free backup was available."""
    with profile_lock(directory):
        source, destination = directory / FREE, directory / PREMIUM
        current, stored = existing(source), existing(destination)
        if current is None or not same_key(current, verified):
            raise ValueError("OpenRouter profile changed during verification")
        if stored and not same_key(stored, verified):
            raise ValueError("A distinct premium credential is already present")
        backup = existing(directory / BACKUP)
        # Rename transfers the protected file without making a plaintext copy.
        os.replace(source, destination)
        if backup and not same_key(backup, verified):
            replace_private(source, backup.get_secret_value().encode("ascii"))
            return True
        return False
