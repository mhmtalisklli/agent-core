import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from uuid import UUID

from agentcore.communication.contracts import (
    ArtifactReference,
    Capability,
    Conversation,
    HistoryMessage,
    InteractiveAction,
    MessageContent,
    NotificationPriority,
    OperatorIdentity,
)
from agentcore.contracts import ApprovalDecision, RunStatus, StartRun
from agentcore.master.commands import CAPABILITIES, Command, CommandName, InvalidCommand, parse
from agentcore.services.runs import Conflict, InvalidInput, NotFound, RunService


@dataclass(frozen=True)
class CommandContext:
    operator: OperatorIdentity
    conversation: Conversation
    inbox_id: UUID
    correlation_id: UUID
    recent: tuple[HistoryMessage, ...]
    now: datetime


@dataclass(frozen=True)
class Reply:
    text: str
    run_id: UUID | None = None
    preference: NotificationPriority | None = None
    required_capability: Capability | None = None
    decision_recorded: bool = False
    artifacts: tuple[ArtifactReference, ...] = ()

    def content(self) -> MessageContent:
        return MessageContent(text=self.text[:4000], artifacts=self.artifacts)


STATUS = {
    RunStatus.QUEUED: "kuyrukta",
    RunStatus.RUNNING: "çalışıyor",
    RunStatus.WAITING: "onay bekliyor",
    RunStatus.SUCCEEDED: "başarılı",
    RunStatus.FAILED: "başarısız",
    RunStatus.REJECTED: "reddedildi",
    RunStatus.CANCELLED: "iptal edildi",
}


class MasterAgent:
    def __init__(
        self,
        runs: RunService,
        worker_ready: Callable[[], bool] | None = None,
        *,
        provider_status: Callable[[], str] | None = None,
        report: Callable[[UUID, UUID], ArtifactReference] | None = None,
    ) -> None:
        self.runs = runs
        self.worker_ready = worker_ready
        self.provider_status = provider_status
        self.report = report

    def handle(
        self,
        context: CommandContext,
        content: MessageContent,
        preference: NotificationPriority,
        action: InteractiveAction | None,
    ) -> Reply:
        try:
            if content.action_id:
                reply = self._callback(context, action)
                if reply.run_id is not None:
                    reply = replace(reply, required_capability=Capability.DECIDE)
                return reply
            if not content.text:
                return Reply(
                    "Bu arayüz şu anda yalnızca komutları ve onay işlemlerini destekliyor."
                )
            command = parse(content.text)
            if command is None:
                return Reply("Doğal dil işleme henüz etkin değil. Komutlar için /help yazın.")
            reply = self.route(context, command, preference)
            capability = CAPABILITIES.get(command.name)
            return (
                replace(reply, required_capability=capability)
                if (capability in context.operator.capabilities)
                else reply
            )
        except InvalidCommand as error:
            return Reply(str(error))
        except NotFound:
            return Reply("Kayıt bulunamadı veya bu operatör için erişilebilir değil.")
        except InvalidInput:
            return Reply("Girdi, iş akışının şemasına uymuyor.")
        except Conflict:
            return Reply("İşlem bu kaydın mevcut durumuyla uyuşmuyor.")

    def _callback(self, context: CommandContext, action: InteractiveAction | None) -> Reply:
        if (
            action is None
            or action.operator_id != context.operator.id
            or action.conversation_id != context.conversation.id
            or action.expires_at <= context.now
            or Capability.DECIDE not in context.operator.capabilities
        ):
            return Reply("Onay işlemi geçersiz, yetkisiz veya süresi dolmuş.")
        approval = self.runs.owned_approval(action.approval_id, context.operator.id)
        if approval.run_id != action.run_id:
            return Reply("Onay işlemi geçersiz.")
        command = CommandName.APPROVE if action.approved else CommandName.REJECT
        return self.route(
            context,
            Command(name=command, identifier=action.approval_id),
            NotificationPriority.NORMAL,
        )

    def route(
        self,
        context: CommandContext,
        command: Command,
        preference: NotificationPriority,
    ) -> Reply:
        """The typed routing boundary is shared by deterministic and future trusted intents."""
        name = command.name
        owner = context.operator.id
        actor = str(owner)
        caps = context.operator.capabilities
        required = CAPABILITIES.get(name)
        if required is not None and required not in caps:
            return Reply("Bu işlem için yetkiniz yok.")
        if name == CommandName.START:
            granted = ", ".join(sorted(caps)) or "yok"
            return Reply(f"Merhaba {context.operator.display_name}. Yetkileriniz: {granted}.")
        if name == CommandName.HELP:
            commands = [
                f"/{item}"
                for item in CommandName
                if CAPABILITIES.get(item) in caps or item in {CommandName.START, CommandName.HELP}
            ]
            return Reply("Komutlar: " + ", ".join(commands) + "\n/run <akış> <JSON nesnesi>")
        if name == CommandName.STATUS:
            self.runs.ready()
            worker = (
                ("hazır" if self.worker_ready() else "hazır değil")
                if self.worker_ready
                else "bilinmiyor"
            )
            provider = f" İletişim: {self.provider_status()}." if self.provider_status else ""
            return Reply(f"Uygulama veritabanı erişilebilir. Yürütücü: {worker}.{provider}")
        if name == CommandName.AGENTS:
            entries = [
                f"{agent.id}@{agent.version}: {'etkin' if agent.active else 'devre dışı'}"
                for agent in self.runs.agents()
            ]
            return Reply("\n".join(entries) or "Kayıtlı ajan yok.")
        if name == CommandName.WORKFLOWS:
            entries = sorted(
                f"{item.id}@{item.version}"
                for item in self.runs.workflows.definitions.values()
                if item.active and item.id in context.operator.workflows
            )
            return Reply("\n".join(entries) or "Yetkili iş akışı yok.")
        if name in {CommandName.TASKS, CommandName.ERRORS}:
            items = self.runs.owned_runs(owner, failed=name == CommandName.ERRORS)
            lines = [
                f"{item.id} · {item.workflow_id} · {STATUS[item.status]}"
                + (f" · {item.error_code}" if item.error_code else "")
                for item in items
            ]
            return Reply("\n".join(lines) or "Eşleşen çalıştırma yok.")
        if name == CommandName.RUN:
            if command.workflow not in context.operator.workflows:
                return Reply("Bu iş akışını başlatma yetkiniz yok.")
            if not command.workflow or command.payload is None:
                raise InvalidCommand("Kullanım: /run <akış> <JSON nesnesi>")
            run = self.runs.submit(
                StartRun(
                    workflow_id=command.workflow,
                    input=command.payload,
                    idempotency_key=f"communication:{context.inbox_id}",
                ),
                actor=actor,
                owner_id=owner,
                origin_ref=context.inbox_id,
                correlation_id=context.correlation_id,
            )
            return Reply(f"{run.id} · {run.workflow_id} · {STATUS[run.status]}", run.id)
        if name == CommandName.APPROVALS:
            approvals = self.runs.owned_approvals(owner)
            return Reply(
                "\n".join(f"{item.id} · çalıştırma {item.run_id}" for item in approvals)
                or "Bekleyen onay yok."
            )
        if name == CommandName.COST:
            return self._cost(owner)
        if name == CommandName.NOTIFICATIONS:
            if command.priority is not None:
                return Reply(
                    f"Bildirim alt sınırı: {command.priority.name}.", preference=command.priority
                )
            return Reply(f"Bildirim alt sınırı: {preference.name}.")
        if command.identifier is None:
            raise InvalidCommand("Geçerli bir kayıt kimliği gerekli.")
        if name in {CommandName.APPROVE, CommandName.REJECT}:
            approval = self.runs.owned_approval(command.identifier, owner)
            decision = ApprovalDecision(approved=name == CommandName.APPROVE)
            self.runs.decide(approval.id, decision, actor)
            return Reply(
                "Onay kaydedildi." if decision.approved else "Ret kararı kaydedildi.",
                approval.run_id,
                decision_recorded=True,
            )
        run = self.runs.owned_run(command.identifier, owner)
        if name == CommandName.REPORT:
            if self.report is None:
                return Reply("Bu kanalda rapor teslimi etkin değil.", run.id)
            return Reply(
                "Doğrulanmış çalıştırma raporu.", run.id, artifacts=(self.report(run.id, owner),)
            )
        if name == CommandName.CANCEL:
            cancelled = self.runs.cancel(run.id, actor)
            text = (
                "İptal edildi."
                if cancelled.status == RunStatus.CANCELLED
                else "İptal isteği kaydedildi."
            )
            return Reply(text, run.id)
        details = f"{run.id} · {run.workflow_id} · {STATUS[run.status]}"
        if run.output is not None:
            details += "\nSonuç: " + json.dumps(run.output, ensure_ascii=False)
        if run.error_code:
            details += f"\nHata kodu: {run.error_code}"
        return Reply(details, run.id)

    def _cost(self, owner: UUID) -> Reply:
        items = self.runs.owned_usage(owner)
        if not items:
            return Reply("Sağlayıcı kullanım kaydı yok. Token ve maliyet bilinmiyor.")

        def summary(values: list[float | int | None]) -> str:
            known = [value for value in values if value is not None]
            unknown = len(values) - len(known)
            if not known:
                return "bilinmiyor"
            return f"{sum(known):g}" + (f" ({unknown} kayıt bilinmiyor)" if unknown else "")

        return Reply(
            f"Son {len(items)} kullanım kaydı. "
            f"Girdi token: {summary([r.input_tokens for r in items])}, "
            f"çıktı token: {summary([r.output_tokens for r in items])}, "
            f"API maliyeti (USD): {summary([r.api_cost_usd for r in items])}, "
            f"yerel işlem (ms): {summary([r.local_compute_ms for r in items])}."
        )
