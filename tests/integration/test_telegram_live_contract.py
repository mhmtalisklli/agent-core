"""Exercise the Telegram wire adapter with real persistence and mocked HTTPS."""

import json
from collections import deque
from threading import Thread
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from test_workflows import wait_until

from agentcore.communication.artifacts import ArtifactStore
from agentcore.communication.contracts import Capability, OperatorBinding, OperatorIdentity
from agentcore.communication.engine import CommunicationEngine, provision_operator
from agentcore.communication.models import AccountRow, MessageRow
from agentcore.contracts import RunStatus
from agentcore.master.service import MasterAgent
from agentcore.telegram.api import TelegramAPI
from agentcore.telegram.provider import BotIdentity, TelegramCommunicationProvider, account_for
from agentcore.workflows.worker import Worker

pytestmark = pytest.mark.postgres


def test_telegram_commands_recovery_scoped_callback_and_artifact(
    settings, service, monkeypatch, tmp_path
):
    bot = BotIdentity(id=uuid4().int % 10**10 + 10000, username="synthetic_bot")
    account = account_for(bot, None)
    owner = OperatorIdentity(
        display_name="Synthetic",
        capabilities=frozenset(Capability),
        workflows=frozenset({"approval"}),
    )
    provision_operator(
        service.sessions,
        account,
        owner,
        OperatorBinding(
            account_id=account.id,
            operator_id=owner.id,
            sender_id="4455",
            recipient_id="4455",
        ),
    )
    updates = deque()
    outbound = []
    offsets = []
    receipts = []
    markup_edits = []

    def receive(seq, text, sender=4455, chat_type="private"):
        updates.append(
            {
                "update_id": seq,
                "message": {
                    "message_id": seq,
                    "chat": {"id": sender, "type": chat_type},
                    "from": {"id": sender, "is_bot": False},
                    "text": text,
                },
            }
        )

    def callback(seq, action, message_id):
        updates.append(
            {
                "update_id": seq,
                "callback_query": {
                    "id": f"cb-{seq}",
                    "from": {"id": 4455, "is_bot": False},
                    "message": {"message_id": message_id, "chat": {"id": 4455, "type": "private"}},
                    "data": action,
                },
            }
        )

    def handler(request):
        name = request.url.path.rsplit("/", 1)[-1]
        if name == "getUpdates":
            payload = json.loads(request.content)
            offset = payload.get("offset", 0)
            offsets.append(offset)
            while updates and updates[0]["update_id"] < offset:
                updates.popleft()
            data = list(updates)
        elif name in {"sendMessage", "sendDocument"}:
            message_id = len(outbound) + 1000
            outbound.append((message_id, name, request.content))
            data = {"message_id": message_id}
        elif name == "answerCallbackQuery":
            receipts.append(json.loads(request.content)["callback_query_id"])
            data = True
        else:
            markup_edits.append(json.loads(request.content))
            data = True
        return httpx.Response(200, json={"ok": True, "result": data})

    transport = httpx.MockTransport(handler)
    artifacts = ArtifactStore(tmp_path / "artifacts", service)
    worker = Worker(settings, service)
    thread = Thread(target=worker.run)
    thread.start()

    def cycle(engine):
        engine.poll()
        while engine.process_next():
            pass
        engine.project_notifications()
        while engine.deliver_next():
            pass

    def until(engine, predicate):
        def step():
            cycle(engine)
            return predicate()

        return wait_until(step)

    def provider(api):
        return TelegramCommunicationProvider(
            api,
            settings,
            bot,
            account,
            read_artifact=artifacts.read,
        )

    def engine(api):
        from datetime import timedelta

        return CommunicationEngine(
            service.sessions.kw["bind"],
            provider(api),
            MasterAgent(service, worker.ready.is_set, report=artifacts.report),
            send_interval=timedelta(0),
        )

    def fail_ack(_):
        raise SystemExit(71)

    receive(1, "/status")
    token = SecretStr("123456:" + "x" * 25)
    try:
        assert worker.ready.wait(5)
        with TelegramAPI(token, transport=transport) as api:
            interrupted = engine(api)
            monkeypatch.setattr(interrupted.provider, "acknowledge", fail_ack)
            with interrupted.start(), pytest.raises(SystemExit):
                wait_until(interrupted.poll)
        with service.sessions() as db:
            assert db.get(AccountRow, account.id).cursor.split(":")[1] == "1"
            assert (
                len(db.scalars(select(MessageRow).where(MessageRow.account_id == account.id)).all())
                == 1
            )
        receive(2, '/run approval {"values":[2,5]}', sender=999)
        receive(3, '/run approval {"values":[2,5]}', chat_type="group")
        receive(4, '/run approval {"values":[2,5]}')
        with TelegramAPI(token, transport=transport) as api:
            active = engine(api)
            with active.start():

                def find_buttons():
                    for msg_id, name, raw in outbound:
                        if name == "sendMessage" and "reply_markup" in (payload := json.loads(raw)):
                            return msg_id, payload["reply_markup"]["inline_keyboard"][0][0][
                                "callback_data"
                            ]
                    return None

                message_id, action = until(active, find_buttons)
                (run,) = service.owned_runs(owner.id)
                assert run.status == RunStatus.WAITING
                callback(5, action, message_id + 55)
                until(
                    active,
                    lambda: any(
                        "geçersiz" in json.loads(raw)["text"]
                        for _, name, raw in outbound
                        if name == "sendMessage"
                    ),
                )
                assert service.get(run.id).status == RunStatus.WAITING
                callback(6, action, message_id)
                callback(7, action, message_id)
                until(active, lambda: service.get(run.id).status == RunStatus.SUCCEEDED)
                receive(8, f"/report {run.id}")
                until(active, lambda: any(name == "sendDocument" for _, name, _ in outbound))
                assert len(service.owned_runs(owner.id)) == 1
                assert (
                    sum(event.action == "approval_granted" for event in service.events(run.id)) == 1
                )
                assert any(
                    b'"total": 7' in raw for _, name, raw in outbound if name == "sendDocument"
                )
                artifact = artifacts.report(run.id, owner.id)
                blob = artifacts.root / f"{artifact.id}.blob"
                other = tmp_path / "outside"
                other.write_bytes(b"outside data")
                blob.unlink()
                blob.symlink_to(other)
                with pytest.raises(OSError):
                    artifacts.read(artifact)
        assert 2 in offsets
        assert "cb-6" in receipts
        assert any(item["message_id"] == message_id for item in markup_edits)
    finally:
        worker.stop.set()
        thread.join(10)


def test_context_model_notification_reaches_only_the_bound_telegram_chat(settings, service):
    from datetime import UTC, datetime, timedelta

    from agentcore.contracts import StartRun
    from agentcore.platform.events import EventKind, record
    from agentcore.platform.scheduler import Scheduler

    bot = BotIdentity(id=uuid4().int % 10**10 + 10000, username="synthetic_context_bot")
    account = account_for(bot, None)
    owner = OperatorIdentity(
        display_name="Synthetic model operator", capabilities=frozenset(Capability)
    )
    provision_operator(
        service.sessions,
        account,
        owner,
        OperatorBinding(
            account_id=account.id, operator_id=owner.id, sender_id="4456", recipient_id="4456"
        ),
    )
    owner_run = service.submit(
        StartRun(workflow_id="deterministic", input={"values": [1]}, idempotency_key=str(uuid4())),
        owner_id=owner.id,
    )
    now = datetime.now(UTC)
    event_key = f"test-context-notification:{uuid4().hex}"
    with service.sessions.begin() as db:
        for _ in range(2):
            record(
                db,
                event_key,
                EventKind.FOOTBALL_MODEL,
                "context_test",
                now,
                {
                    "run": str(owner_run.id),
                    "action": "activated",
                    "family": "goals",
                    "matches": 68,
                    "dates": 16,
                    "loss_delta": -0.24,
                },
                notify=True,
            )

    outbound = []

    def dispatch(request):
        if request.url.path.endswith("/sendMessage"):
            outbound.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 999}})
        return httpx.Response(200, json={"ok": True, "result": []})

    with TelegramAPI(
        SecretStr("100001:" + "z" * 25), transport=httpx.MockTransport(dispatch)
    ) as api:
        provider = TelegramCommunicationProvider(api, settings, bot, account)
        engine = CommunicationEngine(
            service.sessions.kw["bind"],
            provider,
            MasterAgent(service, scheduler=Scheduler(service, {}, lambda: owner.id)),
            send_interval=timedelta(0),
        )
        with engine.start():
            engine.project_notifications()
            while engine.deliver_next():
                pass
            engine.project_notifications()
            while engine.deliver_next():
                pass
    texts = [item for item in outbound if "otomatik olarak etkinleşti" in item.get("text", "")]
    assert len(texts) == 1
    assert str(texts[0]["chat_id"]) == "4456"
    assert "68 doğrulanmış maçta" in texts[0]["text"]
