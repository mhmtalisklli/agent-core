import json
from threading import Event, Thread
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select

from agentcore.communication.contracts import Capability, OperatorBinding, OperatorIdentity
from agentcore.communication.engine import provision_operator
from agentcore.communication.models import AccountRow, MessageRow
from agentcore.local import service as runtime
from agentcore.telegram.api import TelegramAPI
from agentcore.telegram.provider import BotIdentity, account_for
from agentcore.workflows.worker import Worker

pytestmark = pytest.mark.postgres


def test_managed_loop_handles_verified_update_and_releases_account(settings, service, monkeypatch):
    bot = BotIdentity(id=uuid4().int % 10**10 + 10000, username="synthetic_acceptance_bot")
    account = account_for(bot, None)
    owner = OperatorIdentity(display_name="Example", capabilities=frozenset({Capability.STATUS}))
    provision_operator(
        service.sessions,
        account,
        owner,
        OperatorBinding(
            account_id=account.id,
            operator_id=owner.id,
            sender_id="31415",
            recipient_id="31415",
        ),
    )
    settings = settings.model_copy(
        update={
            "telegram_enabled": True,
            "telegram_account_id": account.id,
        }
    )
    update = {
        "update_id": 80,
        "message": {
            "message_id": 101,
            "text": "/status",
            "chat": {"id": 31415, "type": "private"},
            "from": {"id": 31415, "is_bot": False},
        },
    }
    sent = Event()
    messages = []

    def handler(request):
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content)
        if method == "getMe":
            result = dict(bot.model_dump(), is_bot=True)
        elif method == "getWebhookInfo":
            result = {"url": ""}
        elif method == "getUpdates":
            result = [update] if body.get("offset", 0) <= 80 else []
        elif method == "sendMessage":
            messages.append(body)
            sent.set()
            result = {"message_id": 99}
        else:
            raise AssertionError(f"Unexpected operation {method}")
        return httpx.Response(200, json={"ok": True, "result": result})

    transport = httpx.MockTransport(handler)
    from pydantic import SecretStr

    monkeypatch.setattr(runtime, "read_token", lambda _: SecretStr("synthetic"))
    monkeypatch.setattr(
        runtime,
        "TelegramAPI",
        lambda token, **kw: TelegramAPI(token, **kw, transport=transport),
    )
    worker = Worker(settings, service)
    worker.ready.set()
    stop, state = Event(), {}
    thread = Thread(
        target=runtime.telegram_loop,
        args=(settings, service.sessions.kw["bind"], service, worker, stop, state),
    )
    thread.start()
    try:
        assert sent.wait(8)
    finally:
        stop.set()
        thread.join(5)
    assert not thread.is_alive()
    assert state["bot"] == bot.username
    assert not state["poller_owned"] and not state["communication_ready"]
    assert len(messages) == 1
    assert "Yürütücü: hazır." in messages[0]["text"]
    with service.sessions() as db:
        vendor = db.get(AccountRow, account.id)
        assert vendor.last_poll_at is not None
        assert vendor.last_delivery_at is not None
        assert set(
            db.scalars(select(MessageRow.status).where(MessageRow.account_id == account.id))
        ) == {
            "processed",
            "sent",
        }


def test_managed_loop_waits_after_permanent_verification_failure(settings, service, monkeypatch):
    from pydantic import SecretStr

    attempts = []
    entered = Event()
    settings = settings.model_copy(update={"telegram_enabled": True})

    def handler(request):
        attempts.append(request.method)
        entered.set()
        return httpx.Response(401, json={"ok": False})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(runtime, "read_token", lambda _: SecretStr("synthetic"))
    monkeypatch.setattr(
        runtime,
        "TelegramAPI",
        lambda token, **kw: TelegramAPI(token, **kw, transport=transport),
    )
    stop, state = Event(), {}
    worker = Worker(settings, service)
    thread = Thread(
        target=runtime.telegram_loop,
        args=(settings, service.sessions.kw["bind"], service, worker, stop, state),
    )
    thread.start()
    try:
        assert entered.wait(5)
    finally:
        stop.set()
        thread.join(5)
    assert not thread.is_alive()
    assert attempts == ["POST"]
    assert state["error"] == "invalid_token"
    assert state["connectivity"] == "disconnected"
    assert not state["poller_owned"]
