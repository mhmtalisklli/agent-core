import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from threading import Event
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from agentcore.communication.contracts import (
    ActionButton,
    ArtifactReference,
    DeliveryOutcome,
    MessageContent,
    OutboundMessage,
)
from agentcore.settings import Settings
from agentcore.telegram.api import TelegramAPI, TelegramError, read_token
from agentcore.telegram.pairing import PairingChallenge
from agentcore.telegram.provider import (
    BotIdentity,
    TelegramCommunicationProvider,
    account_for,
    bounded_text,
    cursor_parts,
    normalize,
    verify_bot,
)

TOKEN = "123456:" + "x" * 25
BOT = BotIdentity(id=123456, username="synthetic_bot")


def settings():
    return Settings(
        database_url="postgresql://localhost/agentcore",
        operator_token="x" * 32,
        telegram_poll_timeout=1,
    )


def api_for(handler):
    return TelegramAPI(SecretStr(TOKEN), transport=httpx.MockTransport(handler))


def method(request):
    return request.url.path.rsplit("/", 1)[-1]


def success(result):
    return httpx.Response(200, json={"ok": True, "result": result})


def private_update(text="/status"):
    return {
        "update_id": 123,
        "message": {
            "message_id": 1234,
            "chat": {"id": 4455, "type": "private"},
            "from": {"id": 4455, "is_bot": False},
            "text": text,
        },
    }


def output(provider, content=None, dismiss=None):
    return OutboundMessage(
        id=uuid4(),
        account_id=provider.account.id,
        conversation_id=uuid4(),
        correlation_id=uuid4(),
        recipient_id="4455",
        created_at=datetime.now(UTC),
        content=content or MessageContent(text="İşlem tamamlandı 🔔"),
        dismiss_message_id=dismiss,
    )


@pytest.mark.parametrize("active", [False, True])
def test_bot_identity_and_webhook_policy(active):
    methods = []

    def handler(request):
        name = method(request)
        methods.append(name)
        if name == "getMe":
            return success({"id": BOT.id, "username": BOT.username, "is_bot": True})
        return success({"url": "https://example.invalid/webhook" if active else ""})

    with api_for(handler) as api:
        if active:
            with pytest.raises(TelegramError, match="webhook_conflict"):
                verify_bot(api)
        else:
            assert verify_bot(api) == BOT
    assert methods == ["getMe", "getWebhookInfo"]
    assert account_for(BOT, None).id != account_for(BotIdentity(id=1, username="other"), None).id


def test_token_permissions_and_logging(tmp_path, caplog):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    token_file.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        read_token(token_file)
    token_file.chmod(0o600)
    assert read_token(token_file).get_secret_value() == TOKEN

    def handler(request):
        return httpx.Response(401, json={"ok": False, "description": str(request.url)})

    with api_for(handler) as api, caplog.at_level("DEBUG"):
        with pytest.raises(TelegramError, match="invalid_token") as error:
            verify_bot(api)
    assert TOKEN not in str(error.value) and TOKEN not in repr(error.value)
    assert TOKEN not in caplog.text


@pytest.mark.parametrize(
    "kind,error,expected",
    [
        (429, None, DeliveryOutcome.TEMPORARY),
        (403, None, DeliveryOutcome.PERMANENT),
        (401, None, DeliveryOutcome.PERMANENT),
        (400, None, DeliveryOutcome.PERMANENT),
        (500, None, DeliveryOutcome.AMBIGUOUS),
        (None, httpx.ReadTimeout, DeliveryOutcome.AMBIGUOUS),
        (None, httpx.ConnectError, DeliveryOutcome.TEMPORARY),
    ],
)
def test_classified_deliveries(kind, error, expected):
    def handler(request):
        if error:
            raise error(str(request.url), request=request)
        return httpx.Response(kind, json={"ok": False, "parameters": {"retry_after": 9}})

    with api_for(handler) as api:
        provider = TelegramCommunicationProvider(api, settings(), BOT, account_for(BOT, None))
        result = provider.deliver(output(provider))
        assert result.outcome == expected
        assert result.retry_after_seconds == (9 if kind == 429 else None)


def test_poll_documents_callbacks_and_menu():
    exchanges = []
    started = Event()

    async def handler(request):
        name = method(request)
        exchanges.append((name, request.content))
        if name == "getUpdates":
            started.set()
            await asyncio.sleep(0.2)
            return success([private_update()])
        if name in {"sendMessage", "sendDocument"}:
            return success({"message_id": 987})
        return success(True)

    with api_for(handler) as api:
        account = account_for(BOT, None)
        provider = TelegramCommunicationProvider(
            api,
            settings(),
            BOT,
            account,
            read_artifact=lambda _: b"synthetic report",
        )
        provider.register_commands()
        assert provider.receive(None, 20) == []
        assert started.wait(2)
        action = ActionButton(id=uuid4(), label="Onayla")
        assert (
            provider.deliver(
                output(
                    provider,
                    MessageContent(
                        text="Onay bekliyor",
                        actions=(action,),
                    ),
                    dismiss="1234",
                )
            ).external_id
            == "987"
        )
        assert provider.last_poll is None
        cutoff = time.monotonic() + 3
        while not (batch := provider.receive(None, 20)) and time.monotonic() < cutoff:
            time.sleep(0.01)
        assert batch[0].private and batch[0].content.text == "/status"
        provider.acknowledge(batch[0].model_copy(update={"receipt_id": "synthetic-callback"}))
        artifact = ArtifactReference(
            id=uuid4(),
            media_type="text/plain",
            display_name="report.txt",
            size_bytes=16,
            run_id=uuid4(),
            operator_id=uuid4(),
        )
        assert (
            provider.deliver(
                output(
                    provider,
                    MessageContent(
                        text="Rapor",
                        artifacts=(artifact,),
                    ),
                )
            ).outcome
            == DeliveryOutcome.ACCEPTED
        )
    bodies = dict(exchanges)
    assert json.loads(bodies["setMyCommands"])["language_code"] == "tr"
    assert (
        json.loads(bodies["sendMessage"])["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
        == f"ac:{action.id}"
    )
    assert b"synthetic report" in bodies["sendDocument"]
    assert "editMessageReplyMarkup" in bodies and "answerCallbackQuery" in bodies
    assert all(b"allow_paid_broadcast" not in body for body in bodies.values())


def test_normalization_and_inactivity():
    now = datetime.now(UTC)
    account = account_for(BOT, None)
    raw = private_update("/STATUS@synthetic_bot")
    message = normalize(account.id, raw, "initial", now, 4000, BOT.username)
    assert message.content.text == "/STATUS"
    assert cursor_parts(message.cursor, now) == ("initial", 124)
    epoch, offset = cursor_parts(message.cursor, now + timedelta(days=7))
    assert epoch != "initial" and offset is None
    lower = private_update()
    lower["update_id"] = 1
    assert normalize(account.id, lower, epoch, now, 4000, BOT.username).external_id == f"{epoch}:1"
    for rejected in (
        {"update_id": 1, "edited_message": raw["message"]},
        {"update_id": 2, "channel_post": raw["message"]},
        {**raw, "message": {**raw["message"], "forward_origin": {}}},
        {**raw, "message": {**raw["message"], "chat": {"id": 4455, "type": "group"}}},
    ):
        envelope = normalize(account.id, rejected, epoch, now, 4000, BOT.username)
        assert not envelope.private and envelope.content is None
    callback = {
        "update_id": 2,
        "callback_query": {
            "id": "callback",
            "message": raw["message"],
            "from": raw["message"]["from"],
            "data": f"ac:{uuid4()}",
        },
    }
    accepted = normalize(account.id, callback, epoch, now, 4000, BOT.username)
    assert accepted.content.action_id and accepted.source_message_id == "1234"
    assert accepted.receipt_id == "callback"
    assert bounded_text("🔥" * 300, 256).endswith("…")
    assert len(bounded_text("🔥" * 300, 256).encode("utf-16-le")) <= 512


def test_pairing_single_use_expiration_and_unauthorized():
    current = [10.0]
    uuid = uuid4()
    challenge = PairingChallenge(uuid, lambda: current[0], ttl=10)
    message = normalize(
        uuid, private_update(challenge.phrase), "test", datetime.now(UTC), 4000, BOT.username
    )
    challenge.observe(message.model_copy(update={"private": False}))
    challenge.observe(message.model_copy(update={"account_id": uuid4()}))
    challenge.observe(message.model_copy(update={"recipient_id": "333"}))
    assert challenge.candidate is None
    current[0] = 15
    challenge.observe(message)
    assert challenge.confirm(True) == ("4455", "4455")
    with pytest.raises(ValueError, match="consumed"):
        challenge.confirm(True)
    expired = PairingChallenge(uuid, lambda: current[0], ttl=1)
    current[0] = 30
    with pytest.raises(ValueError, match="expired"):
        expired.confirm(True)


def test_network_poll_recovery_and_conflict_stops_polling():
    calls = []

    def handler(request):
        calls.append(method(request))
        if len(calls) == 1:
            raise httpx.ConnectError("synthetic outage", request=request)
        if len(calls) == 2:
            return success([private_update()])
        return httpx.Response(409, json={"ok": False})

    def wait(provider, predicate):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            result = provider.receive(None, 20)
            if predicate(result):
                return
            time.sleep(0.01)
        pytest.fail("Poll outcome was not observed")

    with api_for(handler) as api:
        provider = TelegramCommunicationProvider(api, settings(), BOT, account_for(BOT, None))
        wait(provider, lambda _: provider.poll_error == "untransmitted")
        assert provider.connectivity == "disconnected"
        provider._next_poll = 0
        wait(provider, bool)
        assert provider.connectivity == "healthy"
        wait(provider, lambda _: provider.poll_error == "poll_conflict")
        for _ in range(5):
            assert provider.receive(None, 20) == []
        assert calls == ["getUpdates"] * 3


def test_transport_close_failure_stops_the_worker_without_leaking_token():
    class FailingClose(httpx.MockTransport):
        async def aclose(self):
            raise OSError(TOKEN)

    api = TelegramAPI(SecretStr(TOKEN), transport=FailingClose(lambda _: success(True)))
    with pytest.raises(TelegramError, match="transport_shutdown_failed") as error, api:
        assert api.call("getWebhookInfo") is True
    assert TOKEN not in str(error.value)
    assert not api._thread.is_alive()
    assert api._loop.is_closed()


def test_transport_close_failure_does_not_mask_validation_failure():
    class FailingClose(httpx.MockTransport):
        async def aclose(self):
            raise OSError(TOKEN)

    api = TelegramAPI(SecretStr(TOKEN), transport=FailingClose(lambda _: success(True)))
    with pytest.raises(TelegramError, match="invalid_bot_identity"), api:
        verify_bot(api)
    assert not api._thread.is_alive()
