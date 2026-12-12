from collections.abc import Sequence
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import ColumnElement, String, exists, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, aliased

from agentcore.communication.conditions import Condition
from agentcore.communication.contracts import (
    Capability,
    CommunicationAccount,
    DeliveryOutcome,
    DeliveryStatus,
    Direction,
    HistoryMessage,
    InboundMessage,
    InboxStatus,
    MessageContent,
    NotificationIntent,
    NotificationPriority,
    OperatorBinding,
    OperatorIdentity,
    ResponseStyle,
)
from agentcore.communication.models import (
    AccountRow,
    ActionRow,
    ConditionWatchRow,
    ConversationRow,
    DeliveryRow,
    FollowUpRow,
    MessageRow,
    OperatorRow,
    PreferenceRow,
)
from agentcore.contracts import TERMINAL_STATUSES, RunStatus
from agentcore.persistence.models import ApprovalRow, RunEventRow, RunRow
from agentcore.platform.models import PlatformEventRow


class CommunicationRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def account(self, account_id: UUID, *, lock: bool = False) -> AccountRow | None:
        query = select(AccountRow).where(AccountRow.id == account_id)
        return self.session.scalar(query.with_for_update() if lock else query)

    def provision_account(self, account: CommunicationAccount) -> None:
        self.session.execute(
            insert(AccountRow)
            .values(**account.model_dump())
            .on_conflict_do_nothing(
                index_elements=[AccountRow.id],
            )
        )
        row = self.account(account.id)
        if row is None or (row.provider, row.external_id) != (
            account.provider,
            account.external_id,
        ):
            raise ValueError("Account identifier is already provisioned")

    def provision(
        self,
        account: CommunicationAccount,
        operator: OperatorIdentity,
        binding: OperatorBinding,
        now: datetime,
    ) -> None:
        self.provision_account(account)
        self.session.execute(
            insert(OperatorRow)
            .values(**(operator.model_dump(mode="json") | {"id": operator.id}))
            .on_conflict_do_nothing(
                index_elements=[OperatorRow.id],
            )
        )
        existing = self.session.get(OperatorRow, operator.id)
        if existing is None or OperatorIdentity.model_validate(existing) != operator:
            raise ValueError("Operator identifier is already provisioned with different settings")
        self.session.add(
            ConversationRow(
                id=uuid4(),
                account_id=binding.account_id,
                operator_id=binding.operator_id,
                sender_id=binding.sender_id,
                recipient_id=binding.recipient_id,
                created_at=now,
            )
        )

    def identity(self, conversation_id: UUID) -> tuple[ConversationRow, OperatorRow] | None:
        result = self.session.execute(
            select(ConversationRow, OperatorRow)
            .join(OperatorRow)
            .where(ConversationRow.id == conversation_id, OperatorRow.active.is_(True))
        ).one_or_none()
        return (result[0], result[1]) if result else None

    def ingest(self, message: InboundMessage, now: datetime) -> None:
        conversation = None
        content = message.content
        if content is not None and (content.text is not None or content.action_id is not None):
            content = MessageContent(text=content.text, action_id=content.action_id)
        else:
            content = None
        if message.private and content is not None:
            conversation = self.session.scalar(
                select(ConversationRow)
                .join(OperatorRow)
                .where(
                    ConversationRow.account_id == message.account_id,
                    ConversationRow.sender_id == message.sender_id,
                    ConversationRow.recipient_id == message.recipient_id,
                    OperatorRow.active.is_(True),
                )
            )
        self.session.execute(
            insert(MessageRow)
            .values(
                id=uuid4(),
                account_id=message.account_id,
                direction=Direction.INBOUND,
                conversation_id=conversation.id if conversation else None,
                correlation_id=uuid4(),
                interaction_message_id=message.source_message_id if conversation else None,
                dedup_key=message.external_id,
                status=InboxStatus.RECEIVED if conversation else InboxStatus.REJECTED,
                content=content.model_dump(mode="json") if conversation and content else None,
                priority=0,
                attempts=0,
                retry_at=now,
                created_at=message.received_at,
            )
            .on_conflict_do_nothing(
                index_elements=[MessageRow.account_id, MessageRow.direction, MessageRow.dedup_key],
            )
        )

    def claim(
        self, account_id: UUID, status: str, now: datetime, *, commands_only: bool = False
    ) -> MessageRow | None:
        query = select(MessageRow).where(
            MessageRow.account_id == account_id,
            MessageRow.status == status,
            MessageRow.retry_at <= now,
        )
        if status == DeliveryStatus.PENDING:
            preceding = aliased(MessageRow)
            query = query.where(
                ~exists(
                    select(preceding.sequence).where(
                        preceding.account_id == MessageRow.account_id,
                        preceding.conversation_id == MessageRow.conversation_id,
                        preceding.correlation_id == MessageRow.correlation_id,
                        preceding.direction == Direction.OUTBOUND,
                        preceding.sequence < MessageRow.sequence,
                        preceding.status.in_((DeliveryStatus.PENDING, DeliveryStatus.SENDING)),
                    )
                )
            )
        if commands_only:
            query = query.where(
                func.ltrim(MessageRow.content["text"].astext).startswith("/")
                | MessageRow.content["action_id"].astext.is_not(None)
            )
        return self.session.scalar(
            query.order_by(MessageRow.priority.desc(), MessageRow.sequence)
            .limit(1)
            .with_for_update(skip_locked=True)
        )

    def message(self, message_id: UUID) -> MessageRow | None:
        return self.session.scalar(
            select(MessageRow).where(MessageRow.id == message_id).with_for_update()
        )

    def history(
        self,
        conversation_id: UUID,
        *,
        before: int | None,
        limit: int,
        include_late_replies: bool = False,
    ) -> list[HistoryMessage]:
        visible: ColumnElement[bool] = MessageRow.status.in_(
            (InboxStatus.PROCESSED, DeliveryStatus.SENT)
        )
        if include_late_replies:
            visible |= MessageRow.status.in_(
                (DeliveryStatus.PENDING, DeliveryStatus.SENDING)
            ) & MessageRow.dedup_key.startswith("reply:")
        query = select(MessageRow).where(MessageRow.conversation_id == conversation_id, visible)
        if before is not None and not include_late_replies:
            query = query.where(MessageRow.sequence < before)
        elif before is not None:
            inbound = aliased(MessageRow)
            query = query.where(
                (MessageRow.sequence < before)
                | (
                    (MessageRow.direction == Direction.OUTBOUND)
                    & exists(
                        select(inbound.id).where(
                            inbound.conversation_id == conversation_id,
                            inbound.direction == Direction.INBOUND,
                            inbound.correlation_id == MessageRow.correlation_id,
                            inbound.sequence < before,
                        )
                    )
                )
            )
        rows = self.session.scalars(query.order_by(MessageRow.sequence.desc()).limit(limit)).all()
        return [
            HistoryMessage(
                id=row.sequence,
                direction=Direction(row.direction),
                required_capability=Capability(row.required_capability)
                if row.required_capability
                else None,
                correlation_id=row.correlation_id,
                created_at=row.created_at,
                content=MessageContent.model_validate(row.content),
                run_id=row.run_id,
            )
            for row in reversed(rows)
            if row.content is not None
        ]

    def dialogue_memory(
        self, conversation_id: UUID, operator: OperatorIdentity, now: datetime
    ) -> str:
        recent = self.history(conversation_id, before=None, limit=24)
        relevant = [
            item
            for item in reversed(recent)
            if item.direction == Direction.OUTBOUND
            and set(item.content.read_scopes).issubset(operator.capabilities)
            and (
                item.required_capability is None
                or item.required_capability in operator.capabilities
            )
        ]
        topics = list(dict.fromkeys(name for item in relevant for name in item.content.read_tools))[
            :5
        ]
        profile = self.session.get(PreferenceRow, operator.id)
        style = (
            ResponseStyle(profile.response_style)
            if profile and profile.response_style
            else ResponseStyle.BALANCED
        )
        result = {
            ResponseStyle.CONCISE: "Ali kısa yanıt tercih ediyor.",
            ResponseStyle.BALANCED: "Ali dengeli uzunlukta yanıt tercih ediyor.",
            ResponseStyle.DETAILED: "Ali gerekçeli ve ayrıntılı yanıt tercih ediyor.",
        }[style]
        if topics:
            result += " Son konular: " + ", ".join(topics) + "."
        if Capability.NOTIFICATIONS in operator.capabilities:
            result += f" Etkin koşul takibi: {len(self.conditions(conversation_id, now))}."
        return result

    def set_style(self, operator_id: UUID, style: ResponseStyle) -> None:
        self.session.execute(
            insert(PreferenceRow)
            .values(
                operator_id=operator_id,
                response_style=style,
                minimum_priority=NotificationPriority.NORMAL,
            )
            .on_conflict_do_update(
                index_elements=[PreferenceRow.operator_id], set_={"response_style": style}
            )
        )

    def enqueue(
        self,
        account_id: UUID,
        intent: NotificationIntent,
        now: datetime,
        *,
        suppressed: bool = False,
    ) -> None:
        self.session.execute(
            insert(MessageRow)
            .values(
                id=uuid4(),
                account_id=account_id,
                direction=Direction.OUTBOUND,
                conversation_id=intent.conversation_id,
                correlation_id=intent.correlation_id,
                run_id=intent.run_id,
                required_capability=intent.required_capability,
                interaction_message_id=intent.dismiss_message_id,
                dedup_key=intent.event_key,
                status=DeliveryStatus.SUPPRESSED if suppressed else DeliveryStatus.PENDING,
                content=None if suppressed else intent.content.model_dump(mode="json"),
                priority=int(intent.priority),
                attempts=0,
                retry_at=now,
                created_at=now,
            )
            .on_conflict_do_nothing(
                index_elements=[MessageRow.account_id, MessageRow.direction, MessageRow.dedup_key],
            )
        )

    def preference(self, operator_id: UUID) -> NotificationPriority:
        row = self.session.get(PreferenceRow, operator_id)
        return NotificationPriority(row.minimum_priority) if row else NotificationPriority.NORMAL

    def set_preference(self, operator_id: UUID, priority: NotificationPriority) -> None:
        self.session.execute(
            insert(PreferenceRow)
            .values(
                operator_id=operator_id,
                minimum_priority=int(priority),
            )
            .on_conflict_do_update(
                index_elements=[PreferenceRow.operator_id],
                set_={"minimum_priority": int(priority)},
            )
        )

    def delivered_action(self, conversation_id: UUID, external_id: str, action_id: UUID) -> bool:
        return (
            self.session.scalar(
                select(MessageRow.id)
                .where(
                    MessageRow.conversation_id == conversation_id,
                    MessageRow.direction == Direction.OUTBOUND,
                    MessageRow.external_delivery_id == external_id,
                    MessageRow.status == DeliveryStatus.SENT,
                    MessageRow.content.contains({"actions": [{"id": str(action_id)}]}),
                )
                .limit(1)
            )
            is not None
        )

    def action(self, action_id: UUID) -> ActionRow | None:
        return self.session.get(ActionRow, action_id)

    def add_action(self, row: ActionRow) -> None:
        self.session.add(row)

    def add_delivery(self, row: DeliveryRow) -> None:
        self.session.add(row)

    def delivery(self, message_id: UUID, number: int) -> DeliveryRow | None:
        return self.session.get(DeliveryRow, (message_id, number))

    def summary_recipients(self, account_id: UUID, day_key: str) -> Sequence[ConversationRow]:
        return self.session.scalars(
            select(ConversationRow)
            .join(OperatorRow)
            .where(
                ConversationRow.account_id == account_id,
                OperatorRow.active.is_(True),
                OperatorRow.capabilities.contains([Capability.RUNS]),
                ~exists().where(
                    MessageRow.account_id == account_id,
                    MessageRow.direction == Direction.OUTBOUND,
                    MessageRow.dedup_key == (day_key + ConversationRow.id.cast(String)),
                ),
            )
            .limit(20)
        ).all()

    def conditions(self, conversation: UUID, now: datetime) -> Sequence[ConditionWatchRow]:
        return self.session.scalars(
            select(ConditionWatchRow).where(
                ConditionWatchRow.conversation_id == conversation,
                ConditionWatchRow.expires_at > now,
                ConditionWatchRow.resolved_at.is_(None),
            )
        ).all()

    def watch_condition(self, conversation: UUID, condition: str, now: datetime) -> None:
        self.session.execute(
            insert(ConditionWatchRow)
            .values(
                conversation_id=conversation,
                condition=condition,
                registered_at=now,
                expires_at=now + timedelta(days=7),
            )
            .on_conflict_do_update(
                index_elements=[ConditionWatchRow.conversation_id, ConditionWatchRow.condition],
                set_={
                    "registered_at": now,
                    "expires_at": now + timedelta(days=7),
                    "resolved_at": None,
                },
                where=ConditionWatchRow.resolved_at.is_not(None)
                | (ConditionWatchRow.expires_at <= now),
            )
        )

    def coverage_conditions(
        self, account_id: UUID, now: datetime
    ) -> Sequence[tuple[ConditionWatchRow, ConversationRow, OperatorRow]]:
        query = (
            select(ConditionWatchRow, ConversationRow, OperatorRow)
            .join(ConversationRow, ConversationRow.id == ConditionWatchRow.conversation_id)
            .join(OperatorRow, OperatorRow.id == ConversationRow.operator_id)
            .where(
                ConversationRow.account_id == account_id,
                OperatorRow.active.is_(True),
                ConditionWatchRow.condition.startswith("coverage:"),
                ConditionWatchRow.resolved_at.is_(None),
                ConditionWatchRow.expires_at > now,
            )
            .limit(20)
        )
        return [(watch, chat, operator) for watch, chat, operator in self.session.execute(query)]

    def completed_conditions(
        self, account_id: UUID, now: datetime
    ) -> Sequence[tuple[ConditionWatchRow, ConversationRow, OperatorRow, RunRow]]:
        recovery = exists().where(
            PlatformEventRow.kind == "service_recovered",
            PlatformEventRow.data["run"].astext == RunRow.id.cast(String),
            PlatformEventRow.created_at > ConditionWatchRow.registered_at,
        )
        query = (
            select(ConditionWatchRow, ConversationRow, OperatorRow, RunRow)
            .join(ConversationRow, ConversationRow.id == ConditionWatchRow.conversation_id)
            .join(OperatorRow, OperatorRow.id == ConversationRow.operator_id)
            .join(RunRow, RunRow.owner_id == OperatorRow.id)
            .where(
                ConversationRow.account_id == account_id,
                OperatorRow.active.is_(True),
                ConditionWatchRow.resolved_at.is_(None),
                ConditionWatchRow.expires_at > now,
                RunRow.status == RunStatus.SUCCEEDED,
                RunRow.updated_at > ConditionWatchRow.registered_at,
                (
                    (ConditionWatchRow.condition == Condition.ACQUISITION)
                    & (RunRow.workflow_id == "football_pitch_acquisition")
                    & (RunRow.output["status"].astext == "ready")
                )
                | (
                    (ConditionWatchRow.condition == Condition.EVALUATION)
                    & (RunRow.workflow_id == "model_evaluation")
                )
                | (
                    (ConditionWatchRow.condition == Condition.RECOVERY)
                    & (RunRow.workflow_id == "system_monitor")
                    & recovery
                ),
            )
            .order_by(RunRow.updated_at)
            .limit(20)
        )
        return [
            (watch, chat, operator, run)
            for watch, chat, operator, run in self.session.execute(query)
        ]

    def follow_up(self, conversation_id: UUID, run_id: UUID, expires_at: datetime) -> None:
        self.session.execute(
            insert(FollowUpRow)
            .values(conversation_id=conversation_id, run_id=run_id, expires_at=expires_at)
            .on_conflict_do_update(
                index_elements=[FollowUpRow.conversation_id, FollowUpRow.run_id],
                set_={"expires_at": expires_at},
                where=FollowUpRow.resolved_at.is_(None),
            )
        )

    def completed_followups(
        self, account_id: UUID, now: datetime
    ) -> Sequence[tuple[FollowUpRow, RunRow, ConversationRow, OperatorRow]]:
        query = (
            select(FollowUpRow, RunRow, ConversationRow, OperatorRow)
            .join(RunRow, RunRow.id == FollowUpRow.run_id)
            .join(ConversationRow, ConversationRow.id == FollowUpRow.conversation_id)
            .join(OperatorRow, OperatorRow.id == ConversationRow.operator_id)
            .where(
                ConversationRow.account_id == account_id,
                OperatorRow.active.is_(True),
                RunRow.owner_id == OperatorRow.id,
                RunRow.status.in_(TERMINAL_STATUSES),
                FollowUpRow.resolved_at.is_(None),
                FollowUpRow.expires_at > now,
            )
            .order_by(FollowUpRow.expires_at)
            .limit(20)
        )
        return [
            (watch, run, chat, operator)
            for watch, run, chat, operator in self.session.execute(query)
        ]

    def notification_events(
        self,
        account_id: UUID,
    ) -> Sequence[tuple[RunEventRow, RunRow, ConversationRow, ApprovalRow | None]]:
        source, outbox = aliased(MessageRow), aliased(MessageRow)
        query = (
            select(RunEventRow, RunRow, ConversationRow, ApprovalRow)
            .join(RunRow, RunEventRow.run_id == RunRow.id)
            .outerjoin(source, source.id == RunRow.origin_ref)
            .join(
                ConversationRow,
                (ConversationRow.id == source.conversation_id)
                | (
                    (RunRow.workflow_id == "football_count_promotion")
                    & RunRow.origin_ref.is_(None)
                    & (ConversationRow.operator_id == RunRow.owner_id)
                ),
            )
            .join(OperatorRow, OperatorRow.id == ConversationRow.operator_id)
            .outerjoin(ApprovalRow, ApprovalRow.run_id == RunRow.id)
            .where(
                ConversationRow.account_id == account_id,
                RunRow.owner_id == OperatorRow.id,
                OperatorRow.active.is_(True),
                RunEventRow.status.in_((*TERMINAL_STATUSES, RunStatus.WAITING)),
                ~exists().where(
                    outbox.account_id == account_id,
                    outbox.direction == Direction.OUTBOUND,
                    outbox.dedup_key == ("event:" + RunEventRow.id.cast(String)),
                ),
            )
            .order_by(RunEventRow.id)
            .limit(20)
        )
        return [
            (event, run, conversation, approval)
            for event, run, conversation, approval in self.session.execute(query)
        ]

    def platform_notifications(
        self, account_id: UUID
    ) -> Sequence[tuple[PlatformEventRow, RunRow | None, ConversationRow]]:
        outbox = aliased(MessageRow)
        query = (
            select(PlatformEventRow, RunRow, ConversationRow)
            .outerjoin(RunRow, RunRow.id.cast(String) == PlatformEventRow.data["run"].astext)
            .join(
                ConversationRow,
                (ConversationRow.operator_id == RunRow.owner_id)
                | (
                    RunRow.id.is_(None)
                    & (PlatformEventRow.kind == "schedule_missed")
                    & (
                        ConversationRow.operator_id.cast(String)
                        == PlatformEventRow.data["owner"].astext
                    )
                ),
            )
            .join(OperatorRow, OperatorRow.id == ConversationRow.operator_id)
            .where(
                PlatformEventRow.notify.is_(True),
                ConversationRow.account_id == account_id,
                OperatorRow.active.is_(True),
                ~exists().where(
                    outbox.account_id == account_id,
                    outbox.direction == Direction.OUTBOUND,
                    outbox.dedup_key == ("platform:" + PlatformEventRow.key),
                ),
            )
            .order_by(PlatformEventRow.created_at, PlatformEventRow.key, ConversationRow.id)
            .limit(20)
        )
        return [
            (event, run, conversation) for event, run, conversation in self.session.execute(query)
        ]

    def operational_errors(self, account_id: UUID) -> Sequence[MessageRow]:
        outbox = aliased(MessageRow)
        return self.session.scalars(
            select(MessageRow)
            .where(
                MessageRow.account_id == account_id,
                MessageRow.status == InboxStatus.FAILED,
                MessageRow.conversation_id.is_not(None),
                ~exists().where(
                    outbox.account_id == account_id,
                    outbox.direction == Direction.OUTBOUND,
                    outbox.dedup_key == ("operational:" + MessageRow.id.cast(String)),
                ),
            )
            .order_by(MessageRow.sequence)
            .limit(20)
        ).all()

    def recover(self, account_id: UUID, now: datetime, maximum: int) -> None:
        sending = select(MessageRow.id).where(
            MessageRow.account_id == account_id,
            MessageRow.status == DeliveryStatus.SENDING,
        )
        self.session.execute(
            update(DeliveryRow)
            .where(
                DeliveryRow.message_id.in_(sending),
                DeliveryRow.finished_at.is_(None),
            )
            .values(outcome=DeliveryOutcome.AMBIGUOUS, finished_at=now)
        )
        self.session.execute(
            update(MessageRow)
            .where(
                MessageRow.account_id == account_id,
                MessageRow.status == DeliveryStatus.SENDING,
            )
            .values(status=DeliveryStatus.UNKNOWN, claim_id=None)
        )
        for exhausted, status in ((False, InboxStatus.RECEIVED), (True, InboxStatus.FAILED)):
            budget = MessageRow.attempts >= maximum if exhausted else MessageRow.attempts < maximum
            self.session.execute(
                update(MessageRow)
                .where(
                    MessageRow.account_id == account_id,
                    MessageRow.status == InboxStatus.PROCESSING,
                    budget,
                )
                .values(status=status, retry_at=now, claim_id=None)
            )
