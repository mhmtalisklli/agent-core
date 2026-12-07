import os
import stat
from pathlib import Path

from pydantic import SecretStr


def read_private_key(path: Path) -> SecretStr:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            meta = os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
                raise ValueError
            raw = stream.read(513).decode("ascii").strip()
            if not 16 <= len(raw) <= 512 or any(character.isspace() for character in raw):
                raise ValueError
            return SecretStr(raw)
    except (OSError, ValueError):
        raise ValueError("Protected key unavailable") from None
