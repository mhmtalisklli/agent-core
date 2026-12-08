import sys
import threading
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Thread
from uuid import uuid4

import pytest
from sqlalchemy import select
from test_workflows import wait_until

from agentcore.communication.contracts import (
    Capability,
    CommunicationAccount,
    DeliveryOutcome,
    DeliveryStatus,
    Direction,
    InboxStatus,
    MessageContent,
    MessageDeliveryResult,
    NotificationIntent,
    NotificationPriority,
    OperatorBinding,
    OperatorIdentity,
)
from agentcore.communication.engine import CommunicationEngine, provision_operator
from agentcore.communication.mock import MockCommunicationProvider
from agentcore.communication.models import (
    AccountRow,
    ActionRow,
    ConversationRow,
    DeliveryRow,
    MessageRow,
    OperatorRow,
    PreferenceRow,
)
from agentcore.communication.repository import CommunicationRepository
from agentcore.contracts import ProviderUsage, RunStatus
from agentcore.master.service import MasterAgent
from agentcore.observability.events import handler
from agentcore.workflows.worker import Worker

pytestmark = pytest.mark.postgres


@dataclass
class Time:
    now: datetime

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def harness(service):
    account = CommunicationAccount(provider="mock", external_id=str(uuid4()))
    operator = OperatorIdentity(
        display_name="Synthetic operator",
        capabilities=frozenset(Capability),
        workflows=frozenset({"deterministic", "approval"}),
    )
    binding = OperatorBinding(
        account_id=account.id,
        operator_id=operator.id,
        sender_id="synthetic-sender",
        recipient_id="synthetic-private-chat",
    )
    provision_operator(service.sessions, account, operator, binding)
    provider = MockCommunicationProvider(account)
    clock = Time(datetime.now(UTC))
    return account, operator, binding, provider, clock


def messages(service, account):
    with service.sessions() as db:
        return db.scalars(
            select(MessageRow)
            .where(MessageRow.account_id == account.id)
            .order_by(MessageRow.sequence)
        ).all()


def role(service, account, *, name, sender, recipient, caps):
    operator = OperatorIdentity(display_name=name, capabilities=frozenset(caps))
    binding = OperatorBinding(
        account_id=account.id, operator_id=operator.id, sender_id=sender, recipient_id=recipient
    )
    provision_operator(service.sessions, account, operator, binding)
    return operator


def communication(service, harness, ready=None):
    *_, provider, clock = harness
    engine = service.sessions.kw["bind"]
    return CommunicationEngine(
        engine, provider, MasterAgent(service, ready), clock=clock, send_interval=timedelta(0)
    )


def say(harness, body, **kwargs):
    _, _, binding, provider, _ = harness
    content = body if isinstance(body, MessageContent) else MessageContent(text=body)
    return provider.inject(binding.sender_id, binding.recipient_id, content, **kwargs)


def drain(engine):
    engine.poll()
    while engine.process_next():
        pass
    engine.project_notifications()
    while engine.deliver_next():
        pass


def test_unknown_and_malformed_messages_leave_only_receipt(service, harness):
    account, operator, binding, provider, _ = harness
    stranger = MessageContent(text="sensitive unauthorized marker")
    provider.inject("stranger", binding.recipient_id, stranger)
    provider.inject(binding.sender_id, "incorrect-recipient", stranger)
    provider.inject(binding.sender_id, binding.recipient_id, stranger, private=False)
    provider.inject(binding.sender_id, binding.recipient_id, None)
    engine = communication(service, harness)
    with engine.start():
        drain(engine)
    records = messages(service, account)
    assert len(records) == 4
    assert all(
        row.status == InboxStatus.REJECTED and row.content is None and row.conversation_id is None
        for row in records
    )
    assert provider.delivered == []
    assert service.owned_runs(operator.id) == []
    with pytest.raises(ValueError):
        provision_operator(
            service.sessions, account, operator, binding.model_copy(update={"operator_id": uuid4()})
        )


def test_cursor_and_inbox_roll_back_together(service, harness, monkeypatch):
    account, _, _, provider, _ = harness
    say(harness, "/start")
    engine = communication(service, harness)
    original = CommunicationRepository.ingest

    def fail(self, envelope, now):
        original(self, envelope, now)
        raise RuntimeError("synthetic interruption")

    with engine.start():
        with monkeypatch.context() as patch:
            patch.setattr(CommunicationRepository, "ingest", fail)
            with pytest.raises(RuntimeError):
                engine.poll()
        with service.sessions() as db:
            assert db.get(AccountRow, account.id).cursor is None
        assert messages(service, account) == []
        drain(engine)
    with service.sessions() as db:
        assert db.get(AccountRow, account.id).cursor == "1"
    assert len(provider.delivered) == 1


def test_command_capabilities_history_pagination_and_unknown_cost(service, harness):
    account, operator, binding, provider, _ = harness
    reader = role(
        service,
        account,
        name="Read only",
        sender="reader",
        recipient="reader-chat",
        caps={Capability.STATUS},
    )
    provider.inject(
        "reader", "reader-chat", MessageContent(text='/run deterministic {"values":[9]}')
    )
    for command in (
        "/start",
        "/help",
        "/status",
        "/agents",
        "/workflows",
        "/cost",
        "İşleri göster",
    ):
        say(harness, command)
    say(harness, "/notifications HIGH")
    say(harness, "/notifications")
    engine = communication(service, harness, ready=lambda: False)
    with engine.start():
        drain(engine)
    assert service.owned_runs(reader.id) == []
    replies = [out.content.text for out in provider.delivered]
    assert "Bu işlem için yetkiniz yok." in replies
    assert any("Yürütücü: hazır değil" in reply for reply in replies)
    assert any("hangi işi veya bilgiyi kastettiğini" in reply for reply in replies)
    assert any("Token ve maliyet bilinmiyor" in reply for reply in replies)
    assert any("deterministic@1.0.0" in reply for reply in replies)
    assert any("processing@1.0.0" in reply for reply in replies)
    with service.sessions() as db:
        conversation = db.scalar(
            select(ConversationRow).where(
                ConversationRow.account_id == account.id,
                ConversationRow.sender_id == binding.sender_id,
            )
        )
        assert db.get(PreferenceRow, operator.id).minimum_priority == 30
    restarted = communication(service, harness)
    history = restarted.history(conversation.id, operator.id, limit=3)
    assert len(history) == 3 and history[-1].content.text.endswith("HIGH.")
    before = restarted.history(conversation.id, operator.id, before=history[0].id, limit=3)
    assert max(item.id for item in before) < min(item.id for item in history)
    with pytest.raises(PermissionError):
        restarted.history(conversation.id, reader.id)
    with pytest.raises(ValueError):
        restarted.history(conversation.id, operator.id, limit=51)


def test_submission_replayed_after_business_commit_and_cancelled(service, harness, monkeypatch):
    account, operator, _, provider, _ = harness
    update = say(harness, '/run deterministic {"values":[1,2,4]}')
    engine = communication(service, harness)
    original = engine.master.handle

    def interrupt(*args):
        original(*args)
        raise SystemExit(71)

    with engine.start():
        engine.poll()
        with monkeypatch.context() as patch:
            patch.setattr(engine.master, "handle", interrupt)
            with pytest.raises(SystemExit):
                engine.process_next()
    assert messages(service, account)[0].status == InboxStatus.PROCESSING
    (existing,) = service.owned_runs(operator.id)
    new = communication(service, harness)
    say(harness, '/run deterministic {"values":[1,2,4]}', external_id=update.external_id)
    say(harness, f"/cancel {existing.id}")
    with new.start():
        drain(new)
        assert new.project_notifications() == 0
    (current,) = service.owned_runs(operator.id)
    assert current.id == existing.id and current.status == RunStatus.CANCELLED
    assert len([item for item in provider.delivered if "iptal edildi" in item.content.text]) == 1
    assert sum(row.direction == Direction.INBOUND for row in messages(service, account)) == 2


def test_pending_and_sending_recovery_and_account_ownership(service, harness):
    account, _, _, provider, _ = harness
    say(harness, "/start")
    say(harness, "/status")
    engine = communication(service, harness)
    competing = communication(service, harness)
    with engine.start():
        engine.poll()
        assert engine.process_next() and engine.process_next()
        assert engine._claim_delivery() is not None
        with pytest.raises(RuntimeError, match="already in use"):
            with competing.start():
                pass
    with competing.start():
        assert competing.deliver_next()
        assert not competing.deliver_next()
    rows = [row for row in messages(service, account) if row.direction == Direction.OUTBOUND]
    assert [row.status for row in rows] == [DeliveryStatus.UNKNOWN, DeliveryStatus.SENT]
    assert len(provider.delivered) == 1
    with service.sessions() as db:
        assert db.get(DeliveryRow, (rows[0].id, 1)).outcome == DeliveryOutcome.AMBIGUOUS


def test_outbox_failures_retry_deadline_and_rate_limit(service, harness):
    account, _, _, provider, clock = harness
    for command in ("/start", "/status", "/agents"):
        say(harness, command)
    provider.results = deque(
        [
            MessageDeliveryResult(outcome=DeliveryOutcome.TEMPORARY, retry_after_seconds=10),
            MessageDeliveryResult(outcome=DeliveryOutcome.PERMANENT),
            MessageDeliveryResult(outcome=DeliveryOutcome.AMBIGUOUS),
            MessageDeliveryResult(outcome=DeliveryOutcome.ACCEPTED, external_id="acknowledged"),
        ]
    )
    engine = communication(service, harness)
    with engine.start():
        drain(engine)
        assert not engine.deliver_next()
    clock.advance(9)
    new = communication(service, harness)
    with new.start():
        assert not new.deliver_next()
        clock.advance(1)
        while new.deliver_next():
            pass
    outbound = [row for row in messages(service, account) if row.direction == Direction.OUTBOUND]
    assert [row.status for row in outbound] == [
        DeliveryStatus.FAILED,
        DeliveryStatus.UNKNOWN,
        DeliveryStatus.SENT,
    ]
    assert outbound[0].attempts == 2
    assert outbound[-1].external_delivery_id == "acknowledged"
    assert len(provider.delivered) == 1


def test_outbox_keeps_correlated_pages_in_order_across_retry_and_restart(service, harness):
    account, _, _, provider, clock = harness
    correlation = uuid4()
    with service.sessions.begin() as db:
        conversation_id = db.scalar(
            select(ConversationRow.id).where(ConversationRow.account_id == account.id)
        )
        assert conversation_id is not None
        repository = CommunicationRepository(db)
        for index, batch in enumerate((correlation, correlation, uuid4())):
            page = NotificationIntent(
                event_key=f"test-page-{index}",
                conversation_id=conversation_id,
                correlation_id=batch,
                priority=NotificationPriority.NORMAL,
                content=MessageContent(text=f"Page {index}"),
            )
            repository.enqueue(account.id, page, clock.now)
            repository.enqueue(account.id, page, clock.now)

    provider.results.append(MessageDeliveryResult(outcome=DeliveryOutcome.TEMPORARY))
    engine = communication(service, harness)
    with engine.start():
        assert engine.deliver_next()
        assert engine.deliver_next()
        assert not engine.deliver_next()
    assert [page.content.text for page in provider.delivered] == ["Page 2"]

    clock.advance(2)
    restarted = communication(service, harness)
    with restarted.start():
        while restarted.deliver_next():
            pass
    assert [page.content.text for page in provider.delivered] == ["Page 2", "Page 0", "Page 1"]
    assert [row.attempts for row in messages(service, account)] == [2, 1, 1]


def test_verified_notifications_approval_and_cross_owner_denial(settings, service, harness):
    account, operator, _, provider, clock = harness
    stranger = role(
        service,
        account,
        name="Other",
        sender="other",
        recipient="other-chat",
        caps={Capability.DECIDE, Capability.RUNS},
    )
    say(harness, '/run approval {"values":[2,5]}')
    worker = Worker(settings, service)
    thread = Thread(target=worker.run)
    thread.start()
    try:
        assert worker.ready.wait(5)
        engine = communication(service, harness, worker.ready.is_set)
        with engine.start():
            drain(engine)
            (run,) = service.owned_runs(operator.id)
            wait_until(lambda: service.get(run.id).status == RunStatus.WAITING)
        with engine.start():
            assert engine.project_notifications() == 1
            assert engine.project_notifications() == 0
            assert engine.deliver_next()
            actions = next(
                item.content.actions for item in provider.delivered if item.content.actions
            )
            approve, reject = actions
            provider.inject("other", "other-chat", MessageContent(action_id=approve.id))
            provider.inject("other", "other-chat", MessageContent(text=f"/task {run.id}"))
            say(harness, MessageContent(action_id=approve.id))
            say(harness, MessageContent(action_id=approve.id))
            say(harness, MessageContent(action_id=reject.id))
            drain(engine)
            wait_until(lambda: service.get(run.id).status == RunStatus.SUCCEEDED)
            drain(engine)
            assert engine.project_notifications() == 0
            say(harness, f"/task {run.id}")
            service.record_usage(
                run.id,
                ProviderUsage(
                    provider="mock",
                    model="demo",
                    model_version="1",
                    prompt_version="1",
                    input_tokens=10,
                    api_cost_usd=0,
                ),
            )
            say(harness, "/cost")
            drain(engine)
            clock.advance(901)
            say(harness, MessageContent(action_id=approve.id))
            drain(engine)
        assert service.owned_runs(stranger.id) == []
        audit = service.events(run.id)
        assert sum(item.action == "approval_granted" for item in audit) == 1
        replies = [item.content.text for item in provider.delivered]
        assert sum("Onay kaydedildi." == reply for reply in replies) == 2
        assert sum("başarılı" in reply and '"total": 7' in reply for reply in replies) == 1
        assert "Ali, 2 sayının toplamı 7." in replies
        assert any("çıktı token: bilinmiyor" in reply and "USD): 0" in reply for reply in replies)
        assert any("mevcut durumuyla uyuşmuyor" in reply for reply in replies)
        assert sum("süresi dolmuş" in reply for reply in replies) == 2
        assert any("erişilebilir değil" in reply for reply in replies)
        with service.sessions() as db:
            assert db.get(ActionRow, approve.id).run_id == run.id
    finally:
        worker.stop.set()
        thread.join(10)


def test_outbox_retry_budget_is_bounded(service, harness):
    account, _, _, provider, clock = harness
    say(harness, "/start")
    provider.results = deque([MessageDeliveryResult(outcome=DeliveryOutcome.TEMPORARY)] * 4)
    engine = communication(service, harness)
    with engine.start():
        drain(engine)
        for delay in (2, 4, 30):
            clock.advance(delay)
            engine.deliver_next()
    (outbound,) = [row for row in messages(service, account) if row.direction == Direction.OUTBOUND]
    assert outbound.attempts == 3 and outbound.status == DeliveryStatus.FAILED
    assert len(provider.results) == 1


def test_exhausted_inbox_sanitizes_failure_and_notifies_once(service, harness, monkeypatch, capsys):
    account, _, _, provider, clock = harness
    say(harness, "/status")
    engine = communication(service, harness)

    def fail(*args):
        raise ValueError("sensitive synthetic marker")

    monkeypatch.setattr(engine.master, "handle", fail)
    monkeypatch.setattr(handler, "stream", sys.stderr)
    with engine.start():
        engine.poll()
        for delay in (2, 4, 8):
            assert engine.process_next()
            clock.advance(delay)
        assert not engine.process_next()
        assert engine.project_notifications() == 1
        assert engine.project_notifications() == 0
        assert engine.deliver_next()
    assert messages(service, account)[0].status == InboxStatus.FAILED
    logs = capsys.readouterr().err
    assert logs.count("communication_command_error") == 3
    assert "sensitive synthetic marker" not in logs
    assert "sensitive synthetic marker" not in provider.delivered[0].content.text
    assert "yeniden denemelerden sonra" in provider.delivered[0].content.text


def test_revoked_operator_cannot_send_or_receive_pending_reply(service, harness):
    account, operator, _, provider, _ = harness
    say(harness, "/start")
    engine = communication(service, harness)
    with engine.start():
        assert engine.poll() == 1 and engine.process_next()
        with service.sessions.begin() as db:
            db.get(OperatorRow, operator.id).active = False
        assert not engine.deliver_next()
        say(harness, '/run deterministic {"values":[1,2,4]}')
        drain(engine)
    assert provider.delivered == []
    assert service.owned_runs(operator.id) == []
    assert [row.status for row in messages(service, account)] == [
        InboxStatus.PROCESSED,
        DeliveryStatus.SUPPRESSED,
        InboxStatus.REJECTED,
    ]


def test_account_cursor_cannot_be_reused_with_different_bot_identity(service, harness):
    account = harness[0]
    say(harness, "/start")
    with communication(service, harness).start():
        pass
    wrong = MockCommunicationProvider(account.model_copy(update={"external_id": "another-bot"}))
    impostor = (*harness[:3], wrong, harness[-1])
    with pytest.raises(ValueError, match="not provisioned"):
        with communication(service, impostor).start():
            pytest.fail("Another bot opened the account cursor")


def test_model_inference_does_not_block_slash_delivery_and_rechecks_operator(service, harness):
    from agentcore.master.intents import Intent

    account, operator, _, provider, _ = harness
    entered, release = threading.Event(), threading.Event()

    class Slow:
        async def interpret(self, message, owner, correlation, history):
            entered.set()
            release.wait(3)
            return Intent(kind="run", workflow="deterministic", input={"values": [15, 20, 30]})

    engine = communication(service, harness, ready=lambda: True)
    engine.master.interpreter = Slow()
    say(harness, 'deterministic akışını başlat {"values":[15,20,30]}')
    say(harness, "/start")
    with engine.start():
        try:
            assert engine.poll() == 2
            assert engine.process_next()
            assert entered.wait(2)
            assert engine.process_next() and engine.deliver_next()
            assert provider.delivered[-1].content.text.startswith("Merhaba")
            with service.sessions.begin() as db:
                row = db.get(OperatorRow, operator.id)
                row.capabilities = [item for item in row.capabilities if item != Capability.SUBMIT]
            release.set()
            wait_until(engine.process_next)
            assert engine.deliver_next()
            assert "yetkiniz yok" in provider.delivered[-1].content.text
        finally:
            release.set()
    assert not service.owned_runs(operator.id)


def test_restarted_interpreter_resolves_stored_owner_run_reference(service, harness):
    from agentcore.contracts import StartRun
    from agentcore.master.intents import Intent

    _, operator, _, provider, _ = harness
    run = service.submit(
        StartRun(workflow_id="deterministic", input={"values": [2]}, idempotency_key=str(uuid4())),
        owner_id=operator.id,
    )
    service.cancel(run.id, str(operator.id))
    say(harness, f"/task {run.id}")
    initial = communication(service, harness)
    with initial.start():
        drain(initial)

    class References:
        async def interpret(self, message, owner, correlation, history):
            assert history[-1].run_id == run.id
            return Intent(kind="task", reference="recent")

    restarted = communication(service, harness)
    restarted.master.interpreter = References()
    say(harness, "Son görev tamamlandı mı?")
    with restarted.start():
        assert restarted.poll() == 1 and restarted.process_next()
        assert wait_until(restarted.process_next) and restarted.deliver_next()
    assert str(run.id) not in provider.delivered[-1].content.text
    assert "iptal edildi" in provider.delivered[-1].content.text


def test_batch_permissions_and_ambiguous_follow_up(service, harness):
    from agentcore.master.intents import Intent

    _, operator, _, provider, _ = harness
    first = '{"workflow_id":"deterministic","input":{"values":[2,3]}}'
    unauthorized = '{"workflow_id":"document","input":{"text":"synthetic"}}'
    say(harness, f"/batch [{first},{unauthorized}]")
    initial = communication(service, harness)
    with initial.start():
        drain(initial)
    assert "yetkiniz yok" in provider.delivered[-1].content.text
    assert service.owned_runs(operator.id) == []

    say(harness, f"/batch [{first},{first}]")
    with initial.start():
        drain(initial)
    assert len(service.owned_runs(operator.id)) == 2

    class InterpretReference:
        async def interpret(self, message, owner, correlation, history):
            return Intent(kind="report", reference="recent")

    say(harness, "Bunun raporunu getir.")
    restarted = communication(service, harness)
    restarted.master.interpreter = InterpretReference()
    with restarted.start():
        assert restarted.poll() == 1
        assert restarted.process_next()
        wait_until(restarted.process_next)
        assert restarted.deliver_next()
    reply = provider.delivered[-1].content
    assert "Çalıştırma kimliğini belirtin" in reply.text
    assert not reply.artifacts


def test_master_schedule_commands_and_durable_platform_outbox(service, harness):
    from agentcore.platform.events import EventKind, record
    from agentcore.platform.schedule import Schedule
    from agentcore.platform.scheduler import Scheduler

    account, operator, _, provider, clock = harness
    plan = Schedule(
        id=f"example_{uuid4().hex}",
        workflow="deterministic",
        interval_seconds=600,
        input={"values": [2, 3]},
    )
    scheduler = Scheduler(service, {plan.id: plan}, lambda: operator.id)
    first = communication(service, harness)
    first.master.scheduler = scheduler
    for command in (
        f"/schedulepause {plan.id}",
        f"/scheduleresume {plan.id}",
        f"/runnow {plan.id}",
    ):
        say(harness, command)
        with first.start():
            drain(first)
    assert "duraklatılmış" in provider.delivered[-3].content.text
    assert "etkin" in provider.delivered[-2].content.text
    assert "Kuyruğa alındı" in provider.delivered[-1].content.text
    run = service.owned_runs(operator.id)[0]
    key = f"test:{run.id}"
    with service.sessions.begin() as db:
        record(db, key, EventKind.RECOVERED, plan.id, clock(), {"run": str(run.id)}, notify=True)
    for _ in range(2):
        restarted = communication(service, harness)
        restarted.master.scheduler = scheduler
        with restarted.start():
            drain(restarted)
    assert sum(row.dedup_key == f"platform:{key}" for row in messages(service, account)) == 1


def test_follow_up_survives_restart_and_projects_once(settings, service, harness):
    _, operator, binding, provider, _ = harness
    say(harness, '/run deterministic {"values":[3,4]}')
    say(harness, "Tamam, bitince bana haber ver.")
    first = communication(service, harness)
    with first.start():
        drain(first)
    (run,) = service.owned_runs(operator.id)
    assert any("isteğini kaydettim" in msg.content.text for msg in provider.delivered)
    provider.inject(
        "unauthorized",
        binding.recipient_id,
        MessageContent(text="Tamam, bitince bana haber ver."),
    )
    worker = Worker(settings, service)
    thread = Thread(target=worker.run)
    thread.start()
    try:
        wait_until(lambda: service.get(run.id).status == RunStatus.SUCCEEDED)
        engine = communication(service, harness)
        with engine.start():
            drain(engine)
            drain(engine)
        replies = [msg.content.text for msg in provider.delivered]
        assert sum("haber vermemi istediğin" in reply for reply in replies) == 1
        assert sum("isteğini kaydettim" in reply for reply in replies) == 1
    finally:
        worker.stop.set()
        thread.join(10)


def test_portable_turkish_questions_use_verified_records_without_a_model(service, harness):
    _, _, _, provider, _ = harness
    for question in (
        "Selam nasılsın",
        "Bugün ne yaptınız?",
        "Sistemde sorun var mı?",
        "Kaç maça baktın bugün",
        "Hangi yapay zeka modelimiz çalışıyor",
    ):
        say(harness, question)
    engine = communication(service, harness, ready=lambda: True)
    with engine.start():
        drain(engine)
    replies = [item.content.text for item in provider.delivered]
    assert len(replies) == 5
    assert replies[0].startswith("Selam Ali")
    assert "bugün 0 iş tamamlandı" in replies[1]
    assert "veritabanı erişilebilir" in replies[2]
    assert "futbol araştırması kayıtlarına" in replies[3]
    assert "model yönlendiricisi" in replies[4]


def test_model_overview_navigates_existing_permission_boundary(service, harness):
    from agentcore.master.intents import Intent

    account, _, binding, provider, _ = harness
    role(
        service,
        account,
        name="Limited",
        sender="limited",
        recipient="private",
        caps={Capability.STATUS},
    )

    class OverviewInterpreter:
        async def interpret(self, message, owner, correlation, history):
            return Intent(kind="overview", topic="today")

    engine = communication(service, harness)
    engine.master.interpreter = OverviewInterpreter()
    with engine.start():
        for sender, recipient, phrase in (
            ("limited", "private", "Çalışmalar hangi aşamada?"),
            (binding.sender_id, binding.recipient_id, "Sabahtan bu yana neler halledildi?"),
        ):
            provider.inject(sender, recipient, MessageContent(text=phrase))
            assert engine.poll() == 1 and engine.process_next()
            assert wait_until(engine.process_next) and engine.deliver_next()
    assert "yetkin yok" in provider.delivered[0].content.text
    assert "bugün 0 iş tamamlandı" in provider.delivered[1].content.text


def test_condition_watches_are_durable_and_only_match_future_evidence(service, harness):
    from agentcore.communication.models import ConditionWatchRow
    from agentcore.contracts import StartRun
    from agentcore.persistence.models import RunRow

    account, operator, _, provider, clock = harness

    class OwnerSchedules:
        def owner(self):
            return operator.id

    def research_result(when):
        item = service.submit(
            StartRun(
                workflow_id="deterministic",
                input={"values": [9]},
                idempotency_key=str(uuid4()),
            ),
            owner_id=operator.id,
        )
        with service.sessions.begin() as db:
            row = db.get(RunRow, item.id)
            row.workflow_id = "football_pitch_acquisition"
            row.status = RunStatus.SUCCEEDED
            row.output = {"status": "ready"}
            row.updated_at = when

    research_result(clock.now - timedelta(minutes=1))
    first = communication(service, harness)
    first.master.scheduler = OwnerSchedules()
    say(harness, "/watch acquisition")
    with first.start():
        drain(first)
    assert any("takip kaydedildi" in item.content.text for item in provider.delivered)
    assert not any("koşul doğrulandı" in item.content.text for item in provider.delivered)
    with service.sessions() as db:
        watch = db.scalar(
            select(ConditionWatchRow)
            .join(ConversationRow)
            .where(
                ConversationRow.account_id == account.id,
                ConversationRow.operator_id == operator.id,
            )
        )
        assert watch.resolved_at is None

    research_result(clock.now + timedelta(seconds=1))
    clock.advance(2)
    second = communication(service, harness)
    second.master.scheduler = OwnerSchedules()
    with second.start():
        drain(second)
        drain(second)
    deliveries = [
        item for item in messages(service, account) if item.dedup_key.startswith("condition:")
    ]
    assert len(deliveries) == 1
    assert deliveries[0].status == DeliveryStatus.SENT


def test_dialogue_followups_wait_while_commands_remain_responsive(service, harness):
    from agentcore.master.dialogue import DialogueResult

    started, release = threading.Event(), threading.Event()
    _, _, _, provider, _ = harness

    class SlowDialogue:
        async def run(self, text, owner, correlation, history, tools, authorize, memory):
            if text == "İlk soru":
                started.set()
                assert release.wait(5)
            else:
                assert any(item.content.text == "İlk yanıt" for item in history)
            return DialogueResult(
                "İlk yanıt" if text == "İlk soru" else "Takip yanıtı", frozenset(), ()
            )

    engine = communication(service, harness)
    engine.dialogue = SlowDialogue()
    with engine.start():
        try:
            for message in ("İlk soru", "Peki bunun sonucu?", "/status"):
                say(harness, message)
            assert engine.poll() == 3 and engine.process_next()
            assert started.wait(2)
            assert engine.process_next() and engine.deliver_next()
            assert not engine.process_next()
            assert "veritabanı erişilebilir" in provider.delivered[0].content.text.lower()
        finally:
            release.set()
        assert wait_until(engine.process_next) and engine.deliver_next()
        assert engine.process_next()
        assert wait_until(engine.process_next) and engine.deliver_next()
    assert [entry.content.text for entry in provider.delivered[1:]] == ["İlk yanıt", "Takip yanıtı"]


def test_explicit_response_style_survives_restart_without_changing_priority(service, harness):
    _, operator, _, _, clock = harness
    engine = communication(service, harness)
    say(harness, "/notifications HIGH")
    say(harness, "/style concise")
    with engine.start():
        drain(engine)
    with communication(service, harness).start(), service.sessions() as db:
        chat = db.scalar(select(ConversationRow).where(ConversationRow.operator_id == operator.id))
        repo = CommunicationRepository(db)
        assert repo.preference(operator.id).name == "HIGH"
        assert "kısa yanıt" in repo.dialogue_memory(chat.id, operator, clock.now)
