import os
import stat
from hmac import compare_digest
from pathlib import Path

from pydantic import SecretStr


def read_private_bytes(path: Path, maximum: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        meta = os.fstat(stream.fileno())
        if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
            raise ValueError("Expected a private regular file owned by the current account")
        raw = stream.read(maximum + 1)
        if len(raw) > maximum:
            raise ValueError("Protected file exceeds its size limit")
        return raw


def read_private_key(path: Path) -> SecretStr:
    try:
        raw = read_private_bytes(path, 513).decode("ascii").strip()
        if not 16 <= len(raw) <= 512 or any(character.isspace() for character in raw):
            raise ValueError
        return SecretStr(raw)
    except (OSError, ValueError):
        raise ValueError("Protected key unavailable") from None


def same_key(first: SecretStr, second: SecretStr) -> bool:
    return compare_digest(first.get_secret_value(), second.get_secret_value())


def isolated_openrouter_key(path: Path, *, premium: bool) -> SecretStr:
    credential = read_private_key(path)
    other = path.with_name("openrouter" if premium else "openrouter-premium")
    try:
        other.lstat()
    except FileNotFoundError:
        return credential
    if same_key(credential, read_private_key(other)):
        raise ValueError("OpenRouter profiles require separate keys")
    return credential
