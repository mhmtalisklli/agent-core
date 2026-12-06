from __future__ import annotations

import hashlib
import random
from collections.abc import Callable
from concurrent.futures import Future
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from agentcore.communication.contracts import (
    ArtifactReference,
    CommunicationAccount,
    DeliveryOutcome,
    InboundMessage,
    MessageContent,
    MessageDeliveryResult,
    OutboundMessage,
)
from agentcore.contracts import Contract
from agentcore.settings import Settings
from agentcore.telegram.api import TelegramAPI, TelegramError

INACTIVITY = timedelta(days=6)
COMMAND_MENU = {
    "start": "Kimliğiniz ve yetkileriniz",
    "help": "Kullanılabilir komutlar",
    "status": "Servis durumu",
    "agents": "Kayıtlı ajanlar",
    "workflows": "İş akışları",
    "tasks": "Son çalıştırmalar",
    "task": "Çalıştırma ayrıntıları",
    "run": "İş akışı başlat",
    "batch": "En fazla üç yetkili işi başlat",
    "batchstatus": "İstek içindeki işlerin durumu",
    "capabilities": "Yetkili işlemler",
    "cancel": "İptal iste",
    "approvals": "Bekleyen onaylar",
    "approve": "Onay ver",
    "reject": "Onayı reddet",
    "errors": "Son hatalar",
    "cost": "Kullanım ve maliyet",
    "notifications": "Bildirim tercihleri",
    "report": "Yetkili raporu al",
    "models": "Yapılandırılmış modeller",
    "modelstatus": "Model bağlantı durumu",
    "quota": "Model bütçesi",
    "modelperformance": "Model ölçümleri",
}


class BotIdentity(Contract):
    id: int
    username: str


def verify_bot(api: TelegramAPI) -> BotIdentity:
    details = api.call("getMe")
    if (
        not isinstance(details, dict)
        or details.get("is_bot") is not True
        or type(details.get("id")) is not int
        or details["id"] <= 0
        or not isinstance(details.get("username"), str)
    ):
        raise TelegramError("invalid_bot_identity")
    webhook = api.call("getWebhookInfo")
    if not isinstance(webhook, dict) or webhook.get("url") != "":
        raise TelegramError("webhook_conflict")
    return BotIdentity(id=details["id"], username=details["username"])


def account_for(bot: BotIdentity, account_id: UUID | None) -> CommunicationAccount:
    return CommunicationAccount(
        id=account_id or uuid5(NAMESPACE_URL, f"agentcore:telegram:{bot.id}"),
        provider="telegram",
        external_id=str(bot.id),
    )


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def cursor_parts(cursor: str | None, now: datetime) -> tuple[str, int | None]:
    if cursor is None:
        return "initial", None
    try:
        epoch, value, last = cursor.split(":")
        update_id = int(value)
        occurred = datetime.fromtimestamp(int(last), UTC)
        if update_id <= 0 or not epoch:
            raise ValueError
        if now - occurred >= INACTIVITY:
            return hashlib.sha256(cursor.encode()).hexdigest()[:16], None
        return epoch, update_id + 1
    except (ValueError, OverflowError, OSError):
        raise TelegramError("invalid_cursor") from None


def normalize(
    account_id: UUID,
    raw: dict[str, Any],
    epoch: str,
    now: datetime,
    limit: int,
    bot_name: str,
) -> InboundMessage:
    update_id = raw.get("update_id")
    if type(update_id) is not int or update_id <= 0:
        raise TelegramError("invalid_update_id")
    callback = _object(raw.get("callback_query"))
    message = _object(callback.get("message") if callback else raw.get("message"))
    sender = _object(callback.get("from") if callback else message.get("from"))
    chat = _object(message.get("chat"))
    user_id, chat_id = sender.get("id"), chat.get("id")
    private = (
        chat.get("type") == "private"
        and type(chat_id) is int
        and type(user_id) is int
        and chat_id == user_id
        and user_id > 0
        and sender.get("is_bot") is False
        and not any(field in message for field in ("forward_origin", "forward_date", "sender_chat"))
    )
    content = None
    receipt = callback.get("id")
    message_id = message.get("message_id")
    if private and callback:
        data = callback.get("data")
        if isinstance(data, str) and data.startswith("ac:") and len(data) == 39:
            try:
                content = MessageContent(action_id=UUID(data[3:]))
            except ValueError:
                pass
    elif private:
        value = message.get("text")
        if isinstance(value, str) and 1 <= len(value) <= limit:
            command, separator, remainder = value.partition(" ")
            if command.startswith("/") and "@" in command:
                command, _, addressed_bot = command.partition("@")
                value = (
                    command + separator + remainder
                    if addressed_bot.casefold() == bot_name.casefold()
                    else ""
                )
            if value:
                content = MessageContent(text=value)
    return InboundMessage(
        account_id=account_id,
        external_id=f"{epoch}:{update_id}",
        cursor=f"{epoch}:{update_id}:{int(now.timestamp())}",
        received_at=now,
        sender_id=str(user_id) if private else "unrecognized",
        recipient_id=str(chat_id) if private else "unrecognized",
        private=private,
        content=content,
        receipt_id=receipt if isinstance(receipt, str) and 0 < len(receipt) <= 128 else None,
        source_message_id=str(message_id)
        if private and callback and type(message_id) is int and message_id > 0
        else None,
    )


class TelegramCommunicationProvider:
    def __init__(
        self,
        api: TelegramAPI,
        settings: Settings,
        bot: BotIdentity,
        account: CommunicationAccount,
        *,
        read_artifact: Callable[[ArtifactReference], bytes] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.api, self.settings, self.bot, self.account = api, settings, bot, account
        self.read_artifact, self.clock = read_artifact, clock
        self.connectivity = "unknown"
        self.poll_error: str | None = None
        self.last_poll: datetime | None = None
        self.last_delivery: datetime | None = None
        self._future: Future[list[InboundMessage]] | None = None
        self._next_poll = 0.0
        self._failures = 0

    def register_commands(self) -> None:
        self.api.call(
            "setMyCommands",
            {
                "commands": [
                    {"command": key, "description": value} for key, value in COMMAND_MENU.items()
                ],
                "scope": {"type": "all_private_chats"},
                "language_code": self.settings.telegram_language,
            },
        )

    async def _get_updates(self, cursor: str | None, limit: int) -> list[InboundMessage]:
        epoch, offset = cursor_parts(cursor, self.clock())
        data: dict[str, Any] = {
            "limit": min(limit, self.settings.telegram_batch_size),
            "timeout": self.settings.telegram_poll_timeout,
            "allowed_updates": list(self.settings.telegram_allowed_updates),
        }
        if offset is not None:
            data["offset"] = offset
        updates = await self.api.request(
            "getUpdates", data, poll_timeout=self.settings.telegram_poll_timeout
        )
        if not isinstance(updates, list) or len(updates) > data["limit"]:
            raise TelegramError("invalid_updates")
        now = self.clock()
        messages = [
            normalize(
                self.account.id,
                _object(raw),
                epoch,
                now,
                self.settings.telegram_message_limit,
                self.bot.username,
            )
            for raw in updates
        ]
        ordered = sorted(messages, key=lambda item: int(item.cursor.split(":")[1]))
        if offset is not None:
            ordered = [item for item in ordered if int(item.cursor.split(":")[1]) >= offset]
        return ordered

    def receive(self, cursor: str | None, limit: int) -> list[InboundMessage]:
        if self.poll_error in {"invalid_token", "forbidden", "poll_conflict", "invalid_cursor"}:
            return []
        if self._future is None:
            if monotonic() >= self._next_poll:
                self._future = self.api.submit(self._get_updates(cursor, limit))
            return []
        if not self._future.done():
            return []
        completed, self._future = self._future, None
        try:
            messages = completed.result()
        except TelegramError as error:
            self._failures += 1
            self.poll_error = error.kind
            self.connectivity = (
                "disconnected"
                if error.kind
                in {
                    "invalid_token",
                    "forbidden",
                    "poll_conflict",
                    "untransmitted",
                }
                else "degraded"
            )
            delay = min(self.settings.telegram_retry_ceiling, 2 ** min(self._failures, 8))
            self._next_poll = monotonic() + max(
                error.retry_after or 0, delay * random.uniform(0.8, 1.0)
            )
            return []
        self._failures = 0
        self.poll_error = None
        self.connectivity = "healthy"
        self.last_poll = self.clock()
        return messages

    def acknowledge(self, message: InboundMessage) -> None:
        if message.receipt_id:
            self.api.submit(self._ack_callback(message.receipt_id))

    async def _ack_callback(self, receipt_id: str) -> None:
        try:
            await self.api.request("answerCallbackQuery", {"callback_query_id": receipt_id})
        except TelegramError:
            pass

    def deliver(self, message: OutboundMessage) -> MessageDeliveryResult:
        text = message.content.text or "Rapor"
        data: dict[str, Any] = {"chat_id": message.recipient_id}
        if message.content.actions:
            data["reply_markup"] = {
                "inline_keyboard": [
                    [
                        {"text": action.label, "callback_data": f"ac:{action.id}"}
                        for action in message.content.actions
                    ]
                ]
            }
        try:
            if message.content.artifacts:
                if self.read_artifact is None or len(message.content.artifacts) != 1:
                    return MessageDeliveryResult(outcome=DeliveryOutcome.PERMANENT)
                artifact = message.content.artifacts[0]
                try:
                    blob = self.read_artifact(artifact)
                except (OSError, ValueError, PermissionError):
                    return MessageDeliveryResult(outcome=DeliveryOutcome.PERMANENT)
                data["caption"] = bounded_text(text, 1024)
                result = self.api.submit(
                    self.api.request(
                        "sendDocument",
                        data,
                        document=(artifact.display_name, blob, artifact.media_type),
                    )
                ).result()
            else:
                data["text"] = bounded_text(text, self.settings.telegram_message_limit)
                result = self.api.call("sendMessage", data)
        except TelegramError as error:
            permanent = {"invalid_request", "invalid_token", "forbidden"}
            temporary = {"rate_limited", "untransmitted"}
            outcome = (
                DeliveryOutcome.PERMANENT
                if error.kind in permanent
                else (
                    DeliveryOutcome.TEMPORARY
                    if error.kind in temporary
                    else DeliveryOutcome.AMBIGUOUS
                )
            )
            return MessageDeliveryResult(outcome=outcome, retry_after_seconds=error.retry_after)
        message_id = _object(result).get("message_id")
        if type(message_id) is not int or message_id <= 0:
            return MessageDeliveryResult(outcome=DeliveryOutcome.AMBIGUOUS)
        self.last_delivery = self.clock()
        if message.dismiss_message_id:
            self.api.submit(self._dismiss(message.recipient_id, message.dismiss_message_id))
        return MessageDeliveryResult(outcome=DeliveryOutcome.ACCEPTED, external_id=str(message_id))

    async def _dismiss(self, chat_id: str, message_id: str) -> None:
        try:
            await self.api.request(
                "editMessageReplyMarkup",
                {
                    "chat_id": chat_id,
                    "message_id": int(message_id),
                    "reply_markup": {"inline_keyboard": []},
                },
            )
        except (TelegramError, ValueError):
            pass


def bounded_text(text: str, maximum: int) -> str:
    encoded = text.encode("utf-16-le", errors="replace")
    if len(encoded) <= maximum * 2:
        return text
    return encoded[: (maximum - 1) * 2].decode("utf-16-le", errors="ignore") + "…"
