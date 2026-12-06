from __future__ import annotations

import fcntl
import json
import os
import socket
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from typing import IO, Any


def private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Runtime directory must be private and owned by the current account")


def private_open(path: Path, flags: int, mode: str) -> IO[bytes]:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("Runtime file must be private and owned by the current account")
        return os.fdopen(fd, mode)
    except BaseException:
        os.close(fd)
        raise


def settings_file(path: Path) -> dict[str, str]:
    with private_open(path, os.O_RDONLY, "rb") as stream:
        content = stream.read(16385)
    if len(content) > 16384:
        raise ValueError("Local settings file is larger than expected")
    return {
        key: value
        for line in content.decode("utf-8").splitlines()
        if line.startswith("AGENTCORE_")
        for key, _, value in [line.partition("=")]
    }


def replace_private(path: Path, data: bytes) -> None:
    from tempfile import NamedTemporaryFile

    private_directory(path.parent)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


class Control:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.socket_path = directory / "service.sock"

    def request(self, operation: str) -> dict[str, Any] | None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(2)
            try:
                info = self.socket_path.lstat()
                if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                    raise PermissionError("Invalid service control socket")
                client.connect(str(self.socket_path))
            except (FileNotFoundError, ConnectionRefusedError):
                return None
            client.sendall(operation.encode("ascii") + b"\n")
            with client.makefile("rb") as stream:
                result = json.loads(stream.readline(32768))
                if not isinstance(result, dict):
                    raise ValueError("Invalid service control response")
                return result

    @contextmanager
    def serve(
        self,
        stop: Event,
        snapshot: Callable[[], dict[str, Any]],
    ) -> Iterator[None]:
        private_directory(self.directory)
        with private_open(self.directory / "service.lock", os.O_CREAT | os.O_RDWR, "r+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("AgentCore service is already running") from None
            if self.socket_path.exists() or self.socket_path.is_symlink():
                info = self.socket_path.lstat()
                if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                    raise PermissionError("Refusing to replace an unrelated control path")
                self.socket_path.unlink()
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                server.bind(str(self.socket_path))
                self.socket_path.chmod(0o600)
                server.listen(8)
                server.settimeout(0.2)
                thread = Thread(target=self._listen, args=(server, stop, snapshot), daemon=True)
                thread.start()
                try:
                    yield
                finally:
                    stop.set()
                    thread.join(3)
                    self.socket_path.unlink(missing_ok=True)

    @staticmethod
    def _listen(
        server: socket.socket,
        stop: Event,
        snapshot: Callable[[], dict[str, Any]],
    ) -> None:
        while not stop.is_set():
            try:
                client, _ = server.accept()
            except TimeoutError:
                continue
            with client:
                client.settimeout(1)
                try:
                    # Read a complete line rather than depending on socket packet boundaries.
                    with client.makefile("rb") as stream:
                        operation = stream.readline(32).strip()
                    if operation == b"status":
                        result = snapshot()
                    elif operation == b"stop":
                        result = {"status": "stopping"}
                    else:
                        result = {"status": "invalid_operation"}
                    client.sendall(json.dumps(result).encode("utf-8") + b"\n")
                    if operation == b"stop":
                        stop.set()
                except (OSError, ValueError):
                    continue
