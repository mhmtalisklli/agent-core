import asyncio
import hashlib
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
from zoneinfo import ZoneInfo

from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.communication.conditions import condition_key, condition_label
from agentcore.communication.contracts import (
    ActionButton,
    Capability,
    CommunicationAccount,
    CommunicationProvider,
    Conversation,
    DeliveryOutcome,
    DeliveryStatus,
    HistoryMessage,
    InboundMessage,
    InboxStatus,
    InteractiveAction,
    MessageContent,
    MessageDeliveryResult,
    NotificationIntent,
    NotificationPriority,
    OperatorBinding,
    OperatorIdentity,
    OutboundMessage,
)
from agentcore.communication.models import ActionRow, DeliveryRow
from agentcore.communication.repository import CommunicationRepository
from agentcore.contracts import RunStatus
from agentcore.master.conversation import Topic, topic
from agentcore.master.dialogue import Dialogue, DialogueResult
from agentcore.master.intents import Intent
from agentcore.master.read_tools import catalog
from agentcore.master.service import STATUS, CommandContext, MasterAgent, Reply, arithmetic_intent
from agentcore.observability.events import worker_event

MAX_ATTEMPTS = 3
BATCH_SIZE = 20


@dataclass(frozen=True)
class InboxWork:
    claim: UUID
    context: CommandContext
    content: MessageContent
    preference: NotificationPriority
    action: InteractiveAction | None


class CommunicationEngine:
    _connection_check: Callable[[], object]

    def __init__(
        self,
        database: Engine,
        provider: CommunicationProvider,
        master: MasterAgent,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        send_interval: timedelta = timedelta(milliseconds=250),
        max_attempts: int = MAX_ATTEMPTS,
        summary_hour: int | None = None,
        dialogue: Dialogue | None = None,
    ) -> None:
        if send_interval < timedelta(0):
            raise ValueError("send_interval must be nonnegative")
        self.database = database
        self.sessions = sessionmaker(database)
        self.provider = provider
        self.master = master
        self.clock = clock
        self.send_interval = send_interval
        self.max_attempts = max_attempts
        self.summary_hour = summary_hour
        self.dialogue = dialogue
        self._next_coverage_check: datetime | None = None
        self.account_id = provider.account.id
        self._running = False
        self._pool: ThreadPoolExecutor | None = None
        self._pending: tuple[InboxWork, Future[Intent | DialogueResult | None]] | None = None

    @contextmanager
    def _transaction(self) -> Iterator[CommunicationRepository]:
        with self.sessions.begin() as session:
            yield CommunicationRepository(session)

    @contextmanager
    def start(self) -> Iterator[None]:
        """Acquire the polling, processing and delivery session for this account."""
        if self._running:
            raise RuntimeError("Communication engine is already running")
        lock_key = int.from_bytes(
            hashlib.blake2b(
                self.account_id.bytes, digest_size=8, person=b"agentcore.comm"
            ).digest(),
            byteorder="big",
            signed=True,
        )
        with self.database.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
            if not connection.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": lock_key}):
                raise RuntimeError("Communication account is already in use")
            try:
                with self._transaction() as repo:
                    account = repo.account(self.account_id)
                    expected = self.provider.account
                    if account is None or (account.provider, account.external_id) != (
                        expected.provider,
                        expected.external_id,
                    ):
                        raise ValueError("Communication account is not provisioned")
                    repo.recover(self.account_id, self.clock(), self.max_attempts)
                self._running = True
                if self.master.interpreter is not None or self.dialogue is not None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="agentcore-intent"
                    )
                self._connection_check = lambda: connection.scalar(text("SELECT 1"))
                yield
            finally:
                self._running = False
                if self._pool is not None:
                    self._pool.shutdown(wait=True, cancel_futures=True)
                    self._pool = None
                    self._pending = None
                try:
                    connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": lock_key})
                except Exception:
                    connection.invalidate()
                    raise

    def _guard(self) -> None:
        if not self._running:
            raise RuntimeError("Start the communication engine before processing messages")
        self._connection_check()

    def poll(
        self,
        *,
        observe: Callable[[InboundMessage], None] | None = None,
        redact: Callable[[InboundMessage], bool] | None = None,
    ) -> int:
        self._guard()
        with self._transaction() as repo:
            account = repo.account(self.account_id)
            assert account is not None
            cursor = account.cursor
        batch = self.provider.receive(cursor, BATCH_SIZE)
        accepted = 0
        for message in batch[:BATCH_SIZE]:
            if message.account_id != self.account_id or message.received_at.utcoffset() is None:
                raise ValueError("Transport returned invalid envelope metadata")
            self._guard()
            with self._transaction() as repo:
                account = repo.account(self.account_id, lock=True)
                assert account is not None
                if account.cursor != cursor:
                    raise RuntimeError("Communication cursor changed during polling")
                stored = (
                    message.model_copy(update={"content": None})
                    if redact and redact(message)
                    else message
                )
                repo.ingest(stored, self.clock())
                account.cursor = cursor = message.cursor
                accepted += 1
            if observe:
                observe(message)
            acknowledge = getattr(self.provider, "acknowledge", None)
            if acknowledge is not None:
                acknowledge(message)
        return accepted

    def record_poll(self, when: datetime) -> None:
        self._guard()
        with self._transaction() as repo:
            account = repo.account(self.account_id, lock=True)
            if account is not None:
                account.last_poll_at = when

    def history(
        self,
        conversation_id: UUID,
        operator_id: UUID,
        *,
        before: int | None = None,
        limit: int = 20,
    ) -> list[HistoryMessage]:
        if not 1 <= limit <= 50:
            raise ValueError("History page size must be between 1 and 50")
        with self._transaction() as repo:
            identity = repo.identity(conversation_id)
            if not identity or identity[0].operator_id != operator_id:
                raise PermissionError("Conversation access denied")
            return repo.history(conversation_id, before=before, limit=limit)

    def _claim_inbound(self, *, commands_only: bool = False) -> InboxWork | None:
        now = self.clock()
        with self._transaction() as repo:
            row = repo.claim(
                self.account_id, InboxStatus.RECEIVED, now, commands_only=commands_only
            )
            if row is None:
                return None
            identity = repo.identity(row.conversation_id) if row.conversation_id else None
            if identity is None:
                row.status, row.content = InboxStatus.REJECTED, None
                return None
            conversation, operator = identity
            content = MessageContent.model_validate(row.content)
            action = repo.action(content.action_id) if content.action_id else None
            if (
                content.action_id
                and self.provider.account.provider == "telegram"
                and (
                    row.interaction_message_id is None
                    or not repo.delivered_action(
                        conversation.id,
                        row.interaction_message_id,
                        content.action_id,
                    )
                )
            ):
                action = None
            claim = uuid4()
            row.status, row.claim_id = InboxStatus.PROCESSING, claim
            row.attempts += 1
            context = CommandContext(
                operator=OperatorIdentity.model_validate(operator),
                conversation=Conversation.model_validate(conversation),
                inbox_id=row.id,
                correlation_id=row.correlation_id,
                now=now,
                recent=tuple(
                    repo.history(
                        conversation.id, before=row.sequence, limit=12, include_late_replies=True
                    )
                ),
            )
            return InboxWork(
                claim,
                context,
                content,
                repo.preference(operator.id),
                InteractiveAction.model_validate(action) if action else None,
            )

    def process_next(self) -> bool:
        self._guard()
        if self._pending and self._pending[1].done():
            completed_work, future = self._pending
            self._pending = None
            try:
                result = future.result()
            except Exception:
                worker_event("communication_dialogue_failed")
                result = None
            return self._finish_inbound(
                completed_work,
                interpreted=True,
                intent=result if isinstance(result, Intent) else None,
                dialogue=result if isinstance(result, DialogueResult) else None,
            )
        work = self._claim_inbound(
            commands_only=self.dialogue is not None and self._pending is not None
        )
        if work is None:
            return False
        content = work.content
        interpreter = self.master.interpreter
        if (
            content.text
            and not content.action_id
            and (subject := topic(content.text))
            and (self.dialogue is None or subject == Topic.WATCH)
        ):
            return self._finish_inbound(work, interpreted=True)
        if interpreter and content.text and not content.action_id:
            explicit = arithmetic_intent(content.text)
            if explicit is not None:
                return self._finish_inbound(work, interpreted=True, intent=explicit)
        if (
            self._pool is not None
            and self.dialogue is not None
            and not content.action_id
            and content.text
            and not content.text.lstrip().startswith("/")
        ):
            if self._pending is not None:
                return self._finish_inbound(work, interpreted=True)
            pending_result: Future[Intent | DialogueResult | None] = self._pool.submit(
                asyncio.run, self._read_dialogue(work, content.text)
            )
            self._pending = (work, pending_result)
            return True
        if (
            self._pool is not None
            and interpreter
            and not content.action_id
            and (content.text and not content.text.lstrip().startswith("/"))
        ):
            if self._pending is not None:
                return self._finish_inbound(work, interpreted=True)
            context = work.context
            pending: Future[Intent | DialogueResult | None] = self._pool.submit(
                asyncio.run,
                interpreter.interpret(
                    content.text,
                    context.operator.id,
                    context.correlation_id,
                    context.recent,
                ),
            )
            self._pending = (work, pending)
            return True
        return self._finish_inbound(work)

    async def _read_dialogue(self, work: InboxWork, text: str) -> DialogueResult | None:
        assert self.dialogue is not None
        context = work.context

        def authorize(capability: Capability) -> bool:
            with self._transaction() as repo:
                current = repo.identity(context.conversation.id)
                return bool(
                    current
                    and current[1].id == context.operator.id
                    and capability in current[1].capabilities
                )

        with self._transaction() as repo:
            memory = repo.dialogue_memory(context.conversation.id, context.operator, self.clock())
        return await self.dialogue.run(
            text,
            context.operator.id,
            context.correlation_id,
            context.recent,
            catalog(self.master, context),
            authorize,
            memory,
        )

    def _finish_inbound(
        self,
        work: InboxWork,
        *,
        interpreted: bool = False,
        intent: Intent | None = None,
        dialogue: DialogueResult | None = None,
    ) -> bool:
        context = work.context
        if interpreted:
            with self._transaction() as repo:
                current = repo.identity(context.conversation.id)
                row = repo.message(context.inbox_id)
                if row is None or row.claim_id != work.claim:
                    return False
                if current is None or current[1].id != context.operator.id:
                    row.status, row.content, row.claim_id = InboxStatus.REJECTED, None, None
                    return True
                context = replace(context, operator=OperatorIdentity.model_validate(current[1]))
        try:
            if dialogue is not None:
                reply = Reply(dialogue.text)
            elif work.content.text and (
                work.content.text.strip().split(maxsplit=1)[0:1] in (["/watch"], ["/unwatch"])
            ):
                reply = self._condition_command(context, work.content.text)
            elif interpreted:
                reply = self.master.handle(
                    context,
                    work.content,
                    work.preference,
                    work.action,
                    interpreted=True,
                    intent=intent,
                )
            else:
                reply = self.master.handle(context, work.content, work.preference, work.action)
        except Exception:
            worker_event("communication_command_error")
            self._guard()
            with self._transaction() as repo:
                row = repo.message(context.inbox_id)
                if row is not None and row.claim_id == work.claim:
                    row.status = (
                        InboxStatus.FAILED
                        if row.attempts >= self.max_attempts
                        else InboxStatus.RECEIVED
                    )
                    row.claim_id = None
                    row.retry_at = self.clock() + timedelta(seconds=2**row.attempts)
            return True
        self._guard()
        with self._transaction() as repo:
            row = repo.message(context.inbox_id)
            if row is None or row.claim_id != work.claim:
                return False
            recipient = repo.identity(context.conversation.id)
            if recipient is None:
                row.status, row.content, row.claim_id = InboxStatus.REJECTED, None, None
                return True
            if dialogue and not dialogue.scopes.issubset(recipient[1].capabilities):
                row.status, row.content, row.claim_id = InboxStatus.REJECTED, None, None
                return True
            if reply.response_style is not None:
                if Capability.NOTIFICATIONS not in recipient[1].capabilities:
                    row.status, row.content, row.claim_id = InboxStatus.REJECTED, None, None
                    return True
                repo.set_style(context.operator.id, reply.response_style)
            if reply.preference is not None:
                repo.set_preference(context.operator.id, reply.preference)
            row.status, row.claim_id, row.run_id = InboxStatus.PROCESSED, None, reply.run_id
            if reply.watch_run and reply.run_id:
                repo.follow_up(
                    context.conversation.id, reply.run_id, self.clock() + timedelta(days=7)
                )
            repo.enqueue(
                self.account_id,
                NotificationIntent(
                    event_key=f"reply:{row.id}",
                    conversation_id=context.conversation.id,
                    correlation_id=context.correlation_id,
                    priority=NotificationPriority.NORMAL,
                    content=reply.content()
                    if dialogue is None
                    else MessageContent(
                        text=reply.text,
                        read_scopes=tuple(sorted(dialogue.scopes)),
                        read_tools=dialogue.calls,
                    ),
                    required_capability=reply.required_capability,
                    dismiss_message_id=row.interaction_message_id
                    if reply.decision_recorded
                    else None,
                    run_id=reply.run_id,
                ),
                self.clock(),
            )
            for index, page in enumerate(reply.continuation, start=1):
                repo.enqueue(
                    self.account_id,
                    NotificationIntent(
                        event_key=f"reply:{row.id}:{index}",
                        conversation_id=context.conversation.id,
                        correlation_id=context.correlation_id,
                        priority=NotificationPriority.NORMAL,
                        content=MessageContent(text=page),
                        required_capability=reply.required_capability,
                        run_id=reply.run_id,
                    ),
                    self.clock(),
                )
        return True

    def _condition_command(self, context: CommandContext, text: str) -> Reply:
        scheduler = self.master.scheduler
        if (
            scheduler is None
            or scheduler.owner() != context.operator.id
            or not {Capability.RUNS, Capability.NOTIFICATIONS}.issubset(
                context.operator.capabilities
            )
        ):
            return Reply("Bu bildirim koşuluna erişim yetkin yok.")
        command, _, target = text.strip().partition(" ")
        now = self.clock()
        with self._transaction() as repo:
            current = repo.identity(context.conversation.id)
            if not current or not {Capability.RUNS, Capability.NOTIFICATIONS}.issubset(
                current[1].capabilities
            ):
                return Reply("Bu bildirim koşuluna erişim yetkin yok.")
            active = repo.conditions(context.conversation.id, now)
            if command == "/watch" and not target:
                lines = [condition_label(item.condition) for item in active]
                return Reply("\n".join(lines) or "Etkin koşul takibi yok.")
            try:
                condition = condition_key(target)
            except ValueError:
                return Reply(
                    "İzlenebilir koşullar: acquisition, evaluation, recovery, coverage SAYI."
                )
            if command == "/watch":
                if condition.startswith("coverage:") and self.master.football is None:
                    return Reply("Futbol kapsamı ölçümü bu oturumda etkin değil.")
                if len(active) >= 8 and condition not in {item.condition for item in active}:
                    return Reply("Önce mevcut sekiz takipten birini sonlandır.")
                repo.watch_condition(context.conversation.id, condition, now)
            else:
                for item in active:
                    if item.condition == condition:
                        item.resolved_at = now
                        return Reply("Koşul takibi iptal edildi.")
                return Reply("Bu koşul için etkin takip yok.")
        return Reply(f"{condition_label(condition)} için yedi günlük takip kaydedildi.")

    def project_notifications(self) -> int:
        self._guard()
        now = self.clock()
        with self._transaction() as repo:
            events = repo.notification_events(self.account_id)
            for event, run, conversation, approval in events:
                status = RunStatus(event.status)
                waiting = status == RunStatus.WAITING
                priority = (
                    NotificationPriority.HIGH
                    if waiting or status in (RunStatus.FAILED, RunStatus.CANCELLED)
                    else NotificationPriority.NORMAL
                )
                identity = repo.identity(conversation.id)
                caps = set(identity[1].capabilities) if identity else set()
                capability = Capability.APPROVALS if waiting else Capability.RUNS
                allowed = capability in caps
                stale = waiting and (approval is None or run.status != RunStatus.WAITING)
                suppressed = (
                    not allowed
                    or stale
                    or (not waiting and priority < repo.preference(conversation.operator_id))
                )
                buttons = []
                if waiting and approval and not suppressed and Capability.DECIDE in caps:
                    for approved, label in ((True, "Onayla"), (False, "Reddet")):
                        action_id = uuid4()
                        repo.add_action(
                            ActionRow(
                                id=action_id,
                                operator_id=conversation.operator_id,
                                conversation_id=conversation.id,
                                approval_id=approval.id,
                                run_id=run.id,
                                approved=approved,
                                expires_at=now
                                + (
                                    timedelta(days=7)
                                    if run.workflow_id == "football_count_promotion"
                                    else timedelta(minutes=15)
                                ),
                            )
                        )
                        buttons.append(ActionButton(id=action_id, label=label))
                pages = (
                    self.master.football_messages(run.workflow_id, run.output)
                    if status == RunStatus.SUCCEEDED
                    else []
                )
                if not pages:
                    details = f"Ali, başlattığın iş {STATUS[status]}."
                    if waiting:
                        details = self.master.approval_prompt(run.workflow_id, run.input)
                    if (
                        status == RunStatus.SUCCEEDED
                        and run.workflow_id == "football_count_promotion"
                    ):
                        details = "Ali, onayladığın kategori günlük futbol araştırmasına eklendi."
                    if status == RunStatus.SUCCEEDED and run.workflow_id in {
                        "deterministic",
                        "approval",
                    }:
                        output = run.output or {}
                        total, count = output.get("total"), output.get("count")
                        if isinstance(total, (int, float)) and isinstance(count, int):
                            details = f"Ali, {count} sayının toplamı {total}."
                    pages = [details]
                for index, page in enumerate(pages):
                    repo.enqueue(
                        self.account_id,
                        NotificationIntent(
                            event_key=f"event:{event.id}"
                            if index == 0
                            else f"event:{event.id}:{index}",
                            conversation_id=conversation.id,
                            correlation_id=run.correlation_id,
                            priority=priority,
                            run_id=run.id,
                            content=MessageContent(
                                text=page, actions=tuple(buttons) if index == 0 else ()
                            ),
                            required_capability=capability,
                        ),
                        now,
                        suppressed=suppressed,
                    )
            platform = repo.platform_notifications(self.account_id) if self.master.scheduler else ()
            for platform_event, event_run, conversation in platform:
                details, priority = self.master.platform_notification(
                    platform_event.kind,
                    event_run.id if event_run else None,
                    platform_event.data.get("severity") == "critical",
                    platform_event.data,
                )
                identity = repo.identity(conversation.id)
                suppressed = (
                    identity is None
                    or Capability.RUNS not in identity[1].capabilities
                    or priority < repo.preference(conversation.operator_id)
                )
                football = (
                    self.master.football_messages(event_run.workflow_id, event_run.output)
                    if event_run and platform_event.kind == "report_completed"
                    else []
                )
                for index, page in enumerate(football or [details]):
                    key = f"platform:{platform_event.key}"
                    repo.enqueue(
                        self.account_id,
                        NotificationIntent(
                            event_key=key if index == 0 else f"{key}:{index}",
                            conversation_id=conversation.id,
                            correlation_id=event_run.correlation_id
                            if event_run
                            else uuid5(NAMESPACE_URL, key),
                            priority=priority,
                            run_id=event_run.id if event_run else None,
                            content=MessageContent(
                                text=page,
                                artifacts=()
                                if suppressed or football or not event_run
                                else self.master.platform_attachment(
                                    platform_event.kind, event_run.id, conversation.operator_id
                                ),
                            ),
                            required_capability=Capability.RUNS,
                        ),
                        now,
                        suppressed=suppressed,
                    )
            for watch, run, chat, operator in repo.completed_followups(self.account_id, now):
                watch.resolved_at = now
                if not {Capability.RUNS, Capability.NOTIFICATIONS}.issubset(operator.capabilities):
                    continue
                repo.enqueue(
                    self.account_id,
                    NotificationIntent(
                        event_key=f"followup:{chat.id}:{run.id}",
                        conversation_id=chat.id,
                        correlation_id=run.correlation_id,
                        priority=NotificationPriority.HIGH,
                        content=MessageContent(
                            text=f"Ali, haber vermemi istediğin işin sonucu kayda geçti. "
                            f"Durum: {STATUS[RunStatus(run.status)]}."
                        ),
                        required_capability=Capability.RUNS,
                        run_id=run.id,
                    ),
                    now,
                )
            for condition_watch, chat, operator, run in repo.completed_conditions(
                self.account_id, now
            ):
                if condition_watch.resolved_at is not None:
                    continue
                condition_watch.resolved_at = now
                if not {Capability.RUNS, Capability.NOTIFICATIONS}.issubset(operator.capabilities):
                    continue
                label = condition_label(condition_watch.condition)
                repo.enqueue(
                    self.account_id,
                    NotificationIntent(
                        event_key=f"condition:{chat.id}:{condition_watch.condition}:{run.id}",
                        conversation_id=chat.id,
                        correlation_id=run.correlation_id,
                        priority=NotificationPriority.HIGH,
                        content=MessageContent(
                            text=f"Ali, takip ettiğin koşul doğrulandı. {label}.",
                            read_scopes=(Capability.RUNS, Capability.NOTIFICATIONS),
                        ),
                        required_capability=Capability.NOTIFICATIONS,
                        run_id=run.id,
                    ),
                    now,
                )
            if self.master.football and (
                self._next_coverage_check is None or self._next_coverage_check <= now
            ):
                eligible = repo.coverage_conditions(self.account_id, now)
                if eligible:
                    count = self.master.football_statistics_count()
                    for coverage, chat, operator in eligible:
                        target = int(coverage.condition.partition(":")[2])
                        if count < target:
                            continue
                        coverage.resolved_at = now
                        if not {Capability.RUNS, Capability.NOTIFICATIONS}.issubset(
                            operator.capabilities
                        ):
                            continue
                        repo.enqueue(
                            self.account_id,
                            NotificationIntent(
                                event_key=f"coverage:{chat.id}:{target}:{coverage.registered_at.timestamp()}",
                                conversation_id=chat.id,
                                correlation_id=uuid4(),
                                priority=NotificationPriority.HIGH,
                                content=MessageContent(
                                    text="Ali, bu sezon istatistiği doğrulanan PitchAPI maç sayısı "
                                    f"{count}. Takip ettiğin {target} maç hedefine ulaşıldı.",
                                    read_scopes=(Capability.RUNS, Capability.NOTIFICATIONS),
                                ),
                            ),
                            now,
                        )
                self._next_coverage_check = now + timedelta(minutes=1)
            local = now.astimezone(ZoneInfo("Europe/Istanbul"))
            if self.summary_hour is not None and local.hour >= self.summary_hour:
                prefix = f"activity:{local.date().isoformat()}:"
                for chat in repo.summary_recipients(self.account_id, prefix):
                    repo.enqueue(
                        self.account_id,
                        NotificationIntent(
                            event_key=f"{prefix}{chat.id}",
                            conversation_id=chat.id,
                            correlation_id=uuid4(),
                            priority=NotificationPriority.NORMAL,
                            content=MessageContent(
                                text=self.master.activity(chat.operator_id, now)
                            ),
                            required_capability=Capability.RUNS,
                        ),
                        now,
                        suppressed=repo.preference(chat.operator_id) > NotificationPriority.NORMAL,
                    )
            errors = repo.operational_errors(self.account_id)
            for row in errors:
                assert row.conversation_id is not None
                identity = repo.identity(row.conversation_id)
                priority = NotificationPriority.HIGH
                suppressed = (
                    identity is None
                    or Capability.STATUS not in identity[1].capabilities
                    or priority < repo.preference(identity[0].operator_id)
                )
                repo.enqueue(
                    self.account_id,
                    NotificationIntent(
                        event_key=f"operational:{row.id}",
                        conversation_id=row.conversation_id,
                        correlation_id=row.correlation_id,
                        priority=priority,
                        content=MessageContent(
                            text="Bir komut, yeniden denemelerden sonra işlenemedi."
                        ),
                        required_capability=Capability.STATUS,
                    ),
                    now,
                    suppressed=suppressed,
                )
        return len(events) + len(errors) + len(platform)

    def _claim_delivery(self) -> tuple[UUID, OutboundMessage] | None:
        now = self.clock()
        with self._transaction() as repo:
            account = repo.account(self.account_id, lock=True)
            if account is None or account.next_send_at and account.next_send_at > now:
                return None
            row = repo.claim(self.account_id, DeliveryStatus.PENDING, now)
            if row is None:
                return None
            identity = repo.identity(row.conversation_id) if row.conversation_id else None
            if (
                identity is None
                or identity[0].account_id != self.account_id
                or row.required_capability
                and row.required_capability not in identity[1].capabilities
            ):
                row.status, row.content = DeliveryStatus.SUPPRESSED, None
                return None
            conversation, _ = identity
            content = MessageContent.model_validate(row.content)
            if not set(content.read_scopes).issubset(identity[1].capabilities):
                row.status, row.content = DeliveryStatus.SUPPRESSED, None
                return None
            if any(
                artifact.operator_id != conversation.operator_id for artifact in content.artifacts
            ):
                row.status, row.content = DeliveryStatus.SUPPRESSED, None
                return None
            claim = uuid4()
            row.status, row.claim_id = DeliveryStatus.SENDING, claim
            row.attempts += 1
            account.next_send_at = now + self.send_interval
            repo.add_delivery(DeliveryRow(message_id=row.id, number=row.attempts, started_at=now))
            return claim, OutboundMessage(
                id=row.id,
                account_id=self.account_id,
                conversation_id=conversation.id,
                correlation_id=row.correlation_id,
                recipient_id=conversation.recipient_id,
                created_at=row.created_at,
                content=content,
                dismiss_message_id=row.interaction_message_id,
            )

    def deliver_next(self) -> bool:
        self._guard()
        work = self._claim_delivery()
        if work is None:
            return False
        claim, message = work
        try:
            result = self.provider.deliver(message)
        except Exception:
            worker_event("communication_delivery_unconfirmed")
            result = MessageDeliveryResult(outcome=DeliveryOutcome.AMBIGUOUS)
        self._guard()
        with self._transaction() as repo:
            row = repo.message(message.id)
            if row is None or row.claim_id != claim:
                return False
            attempt = repo.delivery(row.id, row.attempts)
            assert attempt is not None
            now = self.clock()
            attempt.finished_at, attempt.outcome = now, result.outcome
            row.claim_id = None
            if result.outcome == DeliveryOutcome.ACCEPTED:
                row.status, row.external_delivery_id = DeliveryStatus.SENT, result.external_id
                account = repo.account(self.account_id, lock=True)
                if account is not None:
                    account.last_delivery_at = now
            elif result.outcome == DeliveryOutcome.AMBIGUOUS:
                row.status = DeliveryStatus.UNKNOWN
            elif result.outcome == DeliveryOutcome.TEMPORARY and row.attempts < self.max_attempts:
                row.status = DeliveryStatus.PENDING
                row.retry_at = now + timedelta(
                    seconds=max(2**row.attempts, result.retry_after_seconds or 0)
                )
            else:
                row.status = DeliveryStatus.FAILED
            if result.retry_after_seconds is not None:
                account = repo.account(self.account_id, lock=True)
                if account is not None:
                    deadline = now + timedelta(seconds=result.retry_after_seconds)
                    account.next_send_at = max(account.next_send_at or now, deadline)
        return True


def provision_operator(
    sessions: sessionmaker[Session],
    account: CommunicationAccount,
    operator: OperatorIdentity,
    binding: OperatorBinding,
) -> None:
    if account.id != binding.account_id or operator.id != binding.operator_id:
        raise ValueError("Binding must reference the provisioned account and operator")
    with sessions.begin() as session:
        CommunicationRepository(session).provision(account, operator, binding, datetime.now(UTC))
