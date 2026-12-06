from __future__ import annotations

import asyncio
import logging
import os
import re
import stat
from collections.abc import Coroutine
from concurrent.futures import Future
from pathlib import Path
from threading import Thread
from typing import Any

import httpx
from pydantic import SecretStr


class TelegramError(Exception):
    def __init__(self, kind: str, *, retry_after: float | None = None) -> None:
        super().__init__(kind)
        self.kind = kind
        self.retry_after = retry_after


def token_value(value: str) -> SecretStr:
    if not re.fullmatch(r"[0-9]{5,20}:[A-Za-z0-9_-]{20,80}", value):
        raise ValueError("Invalid bot token format")
    return SecretStr(value)


def read_token(path: Path) -> SecretStr:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Bot token file must be private and owned by the current account")
        try:
            return token_value(stream.read(256).decode("ascii").strip())
        except UnicodeError:
            raise ValueError("Invalid bot token format") from None


class TelegramAPI:
    """One asynchronous client with sanitized transport errors and no HTTP wire logging."""

    def __init__(
        self,
        token: SecretStr,
        *,
        connect_timeout: float = 5,
        read_timeout: float = 10,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._token = token
        self._timeout = httpx.Timeout(
            read_timeout,
            connect=connect_timeout,
            pool=connect_timeout,
        )
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._loop = asyncio.new_event_loop()
        # Telegram authenticates in the URL path. Disable request and low-level wire loggers.
        for name in (
            "httpx",
            "httpcore",
            "httpcore.connection",
            "httpcore.http11",
            "httpcore.http2",
            "httpcore.proxy",
            "httpcore.socks",
            "httpcore.connection_pool",
        ):
            log = logging.getLogger(name)
            log.disabled = True
            log.setLevel(logging.CRITICAL + 1)
        self._thread = Thread(target=self._loop.run_forever, name="telegram-https")
        self._thread.start()

    def __enter__(self) -> TelegramAPI:
        return self

    def __exit__(self, _type: object, error: object, _traceback: object) -> None:
        try:
            self.submit(self._close()).result()
        except Exception:
            if error is None:
                raise TelegramError("transport_shutdown_failed") from None
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()

    def submit[T](self, coroutine: Coroutine[Any, Any, T]) -> Future[T]:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop)

    async def _close(self) -> None:
        current = asyncio.current_task()
        outstanding = [task for task in asyncio.all_tasks() if task is not current]
        for task in outstanding:
            task.cancel()
        await asyncio.gather(*outstanding, return_exceptions=True)
        if self._client is not None:
            await self._client.aclose()

    def call(self, method: str, data: dict[str, Any] | None = None) -> Any:
        return self.submit(self.request(method, data)).result()

    async def request(
        self,
        method: str,
        data: dict[str, Any] | None = None,
        *,
        poll_timeout: int = 0,
        document: tuple[str, bytes, str] | None = None,
    ) -> Any:
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                timeout=self._timeout,
                trust_env=False,
                follow_redirects=False,
            )
        url = f"https://api.telegram.org/bot{self._token.get_secret_value()}/{method}"
        timeout = httpx.Timeout(
            connect=self._timeout.connect,
            pool=self._timeout.pool,
            write=self._timeout.write,
            read=(self._timeout.read or 10) + poll_timeout,
        )
        try:
            if document is None:
                response = await self._client.post(url, json=data or {}, timeout=timeout)
            else:
                response = await self._client.post(
                    url,
                    data=data,
                    files={"document": document},
                    timeout=timeout,
                )
        except (httpx.ConnectTimeout, httpx.ConnectError, httpx.PoolTimeout):
            raise TelegramError("untransmitted") from None
        except httpx.HTTPError:
            raise TelegramError("ambiguous") from None
        body: dict[str, Any] = {}
        try:
            value = response.json()
            if isinstance(value, dict):
                body = value
        except (ValueError, UnicodeError):
            pass
        if response.is_success and body.get("ok") is True and "result" in body:
            return body["result"]
        code = body.get("error_code", response.status_code)
        if type(code) is not int:
            raise TelegramError("ambiguous")
        if code == 429:
            parameters = body.get("parameters")
            delay = parameters.get("retry_after") if isinstance(parameters, dict) else None
            retry_after = min(delay, 86400) if type(delay) is int and delay > 0 else 1
            raise TelegramError("rate_limited", retry_after=retry_after)
        known = {
            400: "invalid_request",
            401: "invalid_token",
            403: "forbidden",
            409: "poll_conflict",
        }
        if code in known:
            raise TelegramError(known[code])
        # A server error or invalid acknowledgement after a write could have accepted it.
        raise TelegramError("ambiguous")
