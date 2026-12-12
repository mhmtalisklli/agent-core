import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import JsonValue
from sqlalchemy import func, select

from agentcore.communication.contracts import (
    ArtifactReference,
    Capability,
    Conversation,
    HistoryMessage,
    InteractiveAction,
    MessageContent,
    NotificationPriority,
    OperatorIdentity,
    ResponseStyle,
)
from agentcore.contracts import ApprovalDecision, Payload, RunStatus, StartRun
from agentcore.domains.football.daily.count_lifecycle import TITLES
from agentcore.domains.football.pitch_bulk import statistics_match_count
from agentcore.domains.football.research.models import MODEL_VERSION, NAMES
from agentcore.domains.football.research.service import Request as ResearchRequest
from agentcore.domains.football.services import FootballService
from agentcore.master.commands import CAPABILITIES, Command, CommandName, InvalidCommand, parse
from agentcore.master.conversation import Topic, topic
from agentcore.master.delegation import prepare
from agentcore.master.intents import Intent, TurkishInterpreter
from agentcore.persistence.models import RunRow
from agentcore.platform.scheduler import Scheduler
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
    response_style: ResponseStyle | None = None
    required_capability: Capability | None = None
    decision_recorded: bool = False
    watch_run: bool = False
    continuation: tuple[str, ...] = ()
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


SCHEDULE_COMMANDS = frozenset(
    {
        CommandName.SCHEDULES,
        CommandName.SCHEDULE,
        CommandName.SCHEDULEPAUSE,
        CommandName.SCHEDULERESUME,
        CommandName.RUNNOW,
        CommandName.SYSTEMHEALTH,
        CommandName.MODELRESEARCH,
        CommandName.EVALUATE,
        CommandName.EVALUATIONRESULTS,
    }
)


RESEARCH_COMMANDS = frozenset(
    {
        CommandName.FOOTBALLCOVERAGE,
        CommandName.FOOTBALLMISSING,
        CommandName.FOOTBALLRESEARCHSOURCES,
        CommandName.FOOTBALLDATASTATUS,
        CommandName.FOOTBALLMODELS,
        CommandName.MODELTRAIN,
        CommandName.BACKTEST,
        CommandName.BACKTESTRESULTS,
        CommandName.FOOTBALLRESEARCH,
        CommandName.PREDICTIONAUDIT,
    }
)


FOOTBALL_COMMANDS = frozenset(
    {
        CommandName.FOOTBALL,
        CommandName.LEAGUES,
        CommandName.FIXTURES,
        CommandName.RESULTS,
        CommandName.STANDINGS,
        CommandName.TEAM,
        CommandName.FOOTBALLSYNC,
        CommandName.FOOTBALLSOURCES,
        CommandName.FOOTBALLQUALITY,
        CommandName.FOOTBALLDIGEST,
    }
)


class MasterAgent:
    def __init__(
        self,
        runs: RunService,
        worker_ready: Callable[[], bool] | None = None,
        *,
        provider_status: Callable[[], str] | None = None,
        report: Callable[[UUID, UUID], ArtifactReference] | None = None,
        interpreter: TurkishInterpreter | None = None,
        scheduler: Scheduler | None = None,
        football: FootballService | None = None,
    ) -> None:
        self.runs = runs
        self.worker_ready = worker_ready
        self.provider_status = provider_status
        self.report = report
        self.interpreter = interpreter
        self.scheduler = scheduler
        self.football = football

    def handle(
        self,
        context: CommandContext,
        content: MessageContent,
        preference: NotificationPriority,
        action: InteractiveAction | None,
        *,
        interpreted: bool = False,
        intent: Intent | None = None,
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
            natural = not content.text.lstrip().startswith("/")
            subject = topic(content.text)
            if subject:
                return self._converse(context, subject)
            command = parse(content.text)
            if command is None:
                if not interpreted:
                    return Reply("Ali, hangi işi veya bilgiyi kastettiğini biraz açar mısın?")
                if intent is None:
                    return Reply("Ali, hangi işi veya bilgiyi kastettiğini biraz açar mısın?")
                if intent.kind == "overview" and intent.topic:
                    return self._converse(context, Topic(intent.topic))
                if intent.kind == "conversation":
                    return Reply(
                        "Selam Ali! Bugünkü işler, sistem durumu veya "
                        "futbol araştırması hakkında konuşabiliriz."
                    )
                if intent.kind == "unsupported":
                    return Reply(
                        "Bu istek desteklenmiyor. Onay ve iptal için açık komutları kullanın."
                    )
                if intent.kind == "clarify":
                    return Reply("Hangi çalıştırma veya işlemi istediğinizi netleştirir misiniz?")
                command = self._intent_command(context, content.text, intent)
            reply = self.route(context, command, preference)
            capability = CAPABILITIES.get(command.name)
            if natural and capability in context.operator.capabilities:
                reply = self._present_command(context, command, reply)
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

    def _present_command(self, context: CommandContext, command: Command, reply: Reply) -> Reply:
        owner = context.operator.id
        name = command.name
        if name == CommandName.RUN and reply.run_id:
            return replace(reply, text="Ali, işi sıraya aldım.")
        if name == CommandName.TASK and reply.run_id:
            run = self.runs.owned_run(reply.run_id, owner)
            return replace(reply, text=f"Ali, sözünü ettiğin iş {STATUS[run.status]}.")
        if name == CommandName.STATUS:
            return self._converse(context, Topic.HEALTH)
        if name == CommandName.ERRORS:
            return self._converse(context, Topic.ERROR)
        if name == CommandName.TASKS:
            return replace(reply, text=self.activity(owner, context.now))
        if name == CommandName.AGENTS:
            agents = self.runs.agents()[: command.limit]
            return replace(
                reply,
                text=f"Ali, baktığım {len(agents)} ajandan "
                f"{sum(item.active for item in agents)} tanesi etkin.",
            )
        if name == CommandName.WORKFLOWS:
            active = sum(
                item.active and item.id in context.operator.workflows
                for item in self.runs.workflows.definitions.values()
            )
            return replace(reply, text=f"Ali, çalıştırabileceğin {active} etkin iş akışı var.")
        return reply

    def activity(self, owner: UUID, now: datetime) -> str:
        start = now.astimezone(ZoneInfo("Europe/Istanbul")).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        labels = {
            "football_daily_research": "günlük futbol araştırması",
            "football_prospective_test": "maç öncesi araştırma denemesi",
            "football_pitch_acquisition": "maç verisi toplama",
            "football_advanced_counts": "korner ve diğer maç istatistikleri deneyi",
            "football_performance": "tahmin performansı ölçümü",
            "model_research": "yapay zekâ model araştırması",
            "model_evaluation": "yapay zekâ model değerlendirmesi",
        }
        with self.runs.sessions() as db:
            counts = dict(
                db.execute(
                    select(RunRow.status, func.count())
                    .where(RunRow.owner_id == owner, RunRow.updated_at >= start)
                    .group_by(RunRow.status)
                ).all()
            )
            completed = set(
                db.scalars(
                    select(RunRow.workflow_id)
                    .distinct()
                    .where(
                        RunRow.owner_id == owner,
                        RunRow.updated_at >= start,
                        RunRow.status == RunStatus.SUCCEEDED,
                        RunRow.workflow_id.in_(labels),
                    )
                )
            )
        pending = sum(counts.get(status, 0) for status in (RunStatus.QUEUED, RunStatus.RUNNING))
        failed = counts.get(RunStatus.FAILED, 0)
        approvals = counts.get(RunStatus.WAITING, 0)
        message = f"Ali, bugün {counts.get(RunStatus.SUCCEEDED, 0)} iş tamamlandı."
        highlights = [label for key, label in labels.items() if key in completed][:4]
        if highlights:
            message += " Bugünkü işler arasında " + ", ".join(highlights) + " var."
        message += f" {pending} iş sırada veya yürütülüyor."
        if failed:
            message += f" Bugün {failed} iş başarısız oldu."
        if approvals:
            message += f" {approvals} iş için kararın gerekiyor."
        return message

    def football_statistics_count(self) -> int:
        return statistics_match_count(self.football) if self.football else 0

    def _converse(self, context: CommandContext, subject: Topic) -> Reply:
        owner = context.operator.id
        if subject == Topic.GREETING:
            return Reply(
                "Selam Ali, iyiyim. Bugünkü işler veya futbol araştırması hakkında konuşabiliriz."
            )
        capability = {
            Topic.HEALTH: Capability.STATUS,
            Topic.MODELS: Capability.USAGE,
            Topic.WATCH: Capability.NOTIFICATIONS,
        }.get(subject, Capability.RUNS)
        if capability not in context.operator.capabilities:
            return Reply("Ali, bu bilgiye veya işleme erişim yetkin yok.")
        if subject == Topic.TODAY:
            return Reply(self.activity(owner, context.now), required_capability=capability)
        if subject == Topic.HEALTH:
            self.runs.ready()
            ready = self.worker_ready() if self.worker_ready else None
            worker = {True: "hazır", False: "hazır değil", None: "henüz doğrulanmadı"}[ready]
            return Reply(
                f"Ali, veritabanı erişilebilir. İşleri yürüten servis {worker}.",
                required_capability=capability,
            )
        if subject == Topic.MODELS:
            if not self.interpreter:
                return Reply("Ali, model yönlendiricisi bu oturumda etkin değil.")
            router = self.interpreter.router
            models = ", ".join(model.model for model in router.catalog.for_agent("master"))
            monitoring = (
                self.scheduler.latest_report("system_monitor", owner)
                if self.scheduler and self.scheduler.owner() == owner
                else None
            )
            evidence = (monitoring.output or {}).get("evidence") if monitoring else None
            readiness = evidence.get("ollama_ready") if isinstance(evidence, dict) else None
            local = {
                True: "Son sağlık kontrolünde yerel model erişilebilirdi.",
                False: "Son sağlık kontrolünde yerel modele erişilemedi.",
                None: "Yerel model için güncel sağlık kaydı yok.",
            }[readiness if isinstance(readiness, bool) else None]
            return Reply(
                f"Ali, sohbet için yapılandırılan modeller: {models or 'yok'}. "
                f"{local} Son sohbet çağrısının durumu: {router.last_health}.",
                required_capability=capability,
            )
        if subject == Topic.ERROR:
            failures = self.runs.owned_runs(owner, failed=True)
            return Reply(
                "Ali, başarısız iş kaydı var. Hangi işi inceleyelim?"
                if failures
                else "Ali, erişebildiğim kayıtlarda başarısız iş görünmüyor.",
                required_capability=capability,
            )
        if subject in {Topic.ETA, Topic.WATCH}:
            if Capability.RUNS not in context.operator.capabilities:
                return Reply("Ali, işin kayıtlarına erişim yetkin yok.")
            inbound = {
                item.correlation_id for item in context.recent if item.direction == "inbound"
            }
            replies = {
                item.correlation_id: item.run_id
                for item in context.recent
                if item.direction == "outbound" and item.correlation_id in inbound and item.run_id
            }
            for item in reversed(context.recent):
                if item.direction != "inbound":
                    continue
                previous = topic(item.content.text or "")
                if previous == Topic.CORNERS:
                    return Reply(
                        "Ali, korner modelinin hazır olacağı doğrulanmış bir tarih veya "
                        "bu hedefe bağlı tek bir iş kaydı yok."
                    )
                run_id = item.run_id or replies.get(item.correlation_id)
                if run_id:
                    run = self.runs.owned_run(run_id, owner)
                    if subject == Topic.WATCH and run.status in {
                        RunStatus.QUEUED,
                        RunStatus.RUNNING,
                        RunStatus.WAITING,
                    }:
                        return Reply(
                            "Ali, bu işin sonucu kayda geçtiğinde haber vermek üzere "
                            "isteğini kaydettim.",
                            run.id,
                            required_capability=Capability.RUNS,
                            watch_run=True,
                        )
                    return Reply(
                        f"Ali, sözünü ettiğin iş {STATUS[run.status]}. "
                        "Doğrulanmış bir bitiş tahmini bulunmuyor.",
                        run.id,
                        required_capability=Capability.RUNS,
                    )
                if previous == Topic.DATA:
                    break
            return Reply("Ali, hangi işi kastettiğini söyler misin?")
        if self.football is None or self.scheduler is None or owner != self.scheduler.owner():
            return Reply("Ali, futbol araştırması kayıtlarına bu oturumdan erişemiyorum.")
        if subject == Topic.PERFORMANCE:
            performance = self.football.daily_research.store.latest("daily_performance")
            metrics = performance[0].get("metrics") if performance else None
            result = metrics.get("result") if isinstance(metrics, dict) else None
            count = result.get("count") if isinstance(result, dict) else None
            accuracy = result.get("accuracy") if isinstance(result, dict) else None
            if isinstance(count, int) and isinstance(accuracy, (float, int)):
                score = f"{accuracy:.1%}".replace(".", ",")
                return Reply(
                    f"Ali, son ölçümde gerçek skorla eşleşen {count} maç vardı. "
                    f"En olası sonuç yönü bu örneklemde {score} isabet etti. "
                    "Bu ölçüm sentetik denemeleri içermiyor.",
                    required_capability=capability,
                )
            return Reply(
                "Ali, son performans raporunda doğrulanmış gerçek sonuçlarla "
                "eşleşen bir isabet ölçümü yok.",
                required_capability=capability,
            )
        if subject in {Topic.FOOTBALL, Topic.MATCH_COUNT}:
            daily = self.football.daily_research
            if preferred := daily.owner_report(self.scheduler, owner, context.now):
                found, saved = preferred
                if subject == Topic.MATCH_COUNT:
                    count = len(saved.rows)
                    prepared = sum(bool(row.probabilities) for row in saved.rows)
                    qualifier = (
                        "güncel araştırmada "
                        if saved.revision_of
                        else "maç öncesi denemede "
                        if saved.mode == "prospective_test"
                        else ""
                    )
                    return Reply(
                        f"Ali, bugün {qualifier}{count} maç bağımsız kontrolden geçti. "
                        f"{prepared} maç için olasılık hesabı kaydedildi.",
                        found.id,
                        required_capability=capability,
                    )
                pages = daily.present_saved(saved)
                return Reply(
                    pages[0],
                    found.id,
                    required_capability=capability,
                    continuation=tuple(pages[1:]),
                )
            return Reply("Ali, bugüne ait denetlenmiş maç raporu bulamadım.")
        workflow = {
            Topic.CORNERS: "football_advanced_counts",
            Topic.DATA: "football_pitch_acquisition",
        }[subject]
        report = self.scheduler.latest_report(workflow, owner)
        if report is None:
            return Reply("Ali, bu konu için henüz doğrulanmış bir uzman raporu yok.")
        if subject == Topic.CORNERS:
            stored = self.football.daily_research.store.latest("advanced_count_evaluation")
            results = stored[0].get("results") if stored else None
            corners = results.get("corners") if isinstance(results, dict) else None
            tests = corners.get("test") if isinstance(corners, dict) else None
            evaluation = (
                f"Geçmişten ayrılmış {tests} maçta denendi. "
                if isinstance(tests, int)
                else "Geçmiş maçlar üzerinde deney kaydı var. "
            )
            return Reply(
                "Ali, korner çalışması araştırma aşamasında. "
                + evaluation
                + "Günlük maçlar için korner olasılığı yayımlanmıyor.",
                required_capability=capability,
            )
        usage = self.football.repository.usage().get("pitchapi")
        quota = (
            f" Bugün {usage:,} PitchAPI isteği kullanıldı.".replace(",", ".")
            if usage is not None
            else ""
        )
        data = report.output or {}
        observed = data.get("observed")
        batch = f" Bu partide {observed} veri kaydı işlendi." if isinstance(observed, int) else ""
        stamp = report.updated_at.astimezone(ZoneInfo("Europe/Istanbul")).strftime("%d.%m %H:%M")
        return Reply(
            f"Ali, son başarılı maç verisi toplama işi {stamp} İstanbul saatinde tamamlandı."
            + batch
            + quota,
            report.id,
            required_capability=capability,
        )

    @staticmethod
    def football_messages(workflow: str, output: dict[str, JsonValue] | None) -> list[str]:
        if workflow not in {
            "football_daily_research",
            "football_prospective_test",
            "football_performance",
        }:
            return []
        pages = (output or {}).get("owner_messages")
        if isinstance(pages, list) and pages and all(isinstance(page, str) for page in pages):
            return [page for page in pages if isinstance(page, str)]
        return ["Ali, doğrulanmış maç ayrıntıları bu raporda mevcut değil."]

    @staticmethod
    def approval_prompt(workflow: str, payload: dict[str, JsonValue]) -> str:
        if workflow == "football_count_promotion":
            candidate = payload.get("candidate")
            parts = candidate.split(":") if isinstance(candidate, str) else []
            if len(parts) == 4:
                label = TITLES.get(parts[1], "İleri maç istatistiği")
                competition = parts[2].replace("_", " ")
                return (
                    f"Ali, {label.lower()} modeli ({competition}) geçmiş testleri ve "
                    "en az 100 ileriye dönük maçlık gölge değerlendirmesini geçti. "
                    "Bu kategoriyi günlük rapora eklemek için onayını bekliyorum."
                )
        return "Ali, başlattığın iş devam etmek için onayını bekliyor."

    def platform_notification(
        self, kind: str, run_id: UUID | None, critical: bool = False, data: Payload | None = None
    ) -> tuple[str, NotificationPriority]:
        if kind == "football_model_lifecycle" and data:
            groups = {
                "goals": "maç sonucu, goller, karşılıklı gol ve devreler",
                "corners": "kornerler",
                "shots": "şutlar ve isabetli şutlar",
                "yellow_cards": "sarı kartlar",
                "red_cards": "kırmızı kartlar",
                "fouls": "fauller",
            }
            group = groups.get(str(data.get("family")), "futbol modeli")
            action = data.get("action")
            matches, days, loss = data.get("matches"), data.get("dates"), data.get("loss_delta")
            if (
                action == "activated"
                and type(matches) is int
                and type(days) is int
                and type(loss) is float
            ):
                return (
                    f"Ali, {group} için yeni model otomatik olarak etkinleşti. "
                    f"{days} farklı gündeki {matches} doğrulanmış maçta tahmin hatası "
                    f"karşılaştırma ölçümünde ortalama {abs(loss):.3f} puan düştü. "
                    "Önceki model güvenli dönüş için saklandı.",
                    NotificationPriority.HIGH,
                )
            if action in ("suspended", "rolled_back"):
                text = (
                    "Doğrulanmış maçlarda performans düştü."
                    if type(matches) is int and matches > 0
                    else "Model bütünlüğü veya kullanılabilir veri denetiminde sorun saptandı."
                )
                return (
                    f"Ali, {group} için önceki güvenli modele dönüldü. {text}",
                    NotificationPriority.HIGH,
                )
        if kind == "source_trial_expiring" and data:
            threshold, until = data.get("threshold"), data.get("expires_at")
            if type(threshold) is int and threshold in (72, 48, 24) and isinstance(until, str):
                try:
                    expiry = datetime.fromisoformat(until)
                    if expiry.tzinfo is None:
                        raise ValueError
                    local = expiry.astimezone(ZoneInfo("Europe/Istanbul")).strftime(
                        "%d.%m.%Y %H.%M"
                    )
                except ValueError:
                    pass
                else:
                    renewal = (
                        " Sağlayıcı otomatik yenilemenin kapalı olduğunu doğruladı."
                        if data.get("renewal") == "off"
                        else " Sağlayıcı hesabındaki yenileme durumunu kontrol et."
                    )
                    if data.get("deadline_kind") == "local":
                        return (
                            f"StatPal için yerel çalışma süresinin dolmasına {threshold} saatten "
                            f"az kaldı. Sınır {local} (İstanbul).{renewal}",
                            NotificationPriority.HIGH,
                        )
                    return (
                        f"StatPal denemesinin bitmesine {threshold} saatten az kaldı. "
                        f"Bitiş {local} (İstanbul). Veri alımı bitişten önce durur.{renewal}",
                        NotificationPriority.HIGH,
                    )
        labels = {
            "service_degraded": (
                "AgentCore sağlık denetimi bir aksama doğruladı.",
                NotificationPriority.HIGH,
            ),
            "service_recovered": (
                "AgentCore sağlık denetimi toparlanmayı doğruladı.",
                NotificationPriority.HIGH,
            ),
            "schedule_missed": (
                "Öncelikli futbol işi planlanan zaman aralığında başlayamadı.",
                NotificationPriority.HIGH,
            ),
            "workflow_cancelled": ("Zamanlanan iş iptal edildi.", NotificationPriority.NORMAL),
            "schedule_overdue": (
                "Öncelikli iş bekleme veya çalışma süresini aştı. Durumunu takip ediyorum.",
                NotificationPriority.HIGH,
            ),
            "scheduled_output_missing": (
                "Günlük futbol çıktısı eksik. Kurtarma işlemi takip ediliyor.",
                NotificationPriority.HIGH,
            ),
            "workflow_failed": (
                "Zamanlanan iş yeniden denemelerden sonra başarısız.",
                NotificationPriority.HIGH,
            ),
            "new_model_discovered": (
                "Model kataloğu araştırma raporu hazır.",
                NotificationPriority.NORMAL,
            ),
            "model_free_eligibility_changed": (
                "Model ücretsiz hesap doğrulama durumu veya sona erme uyarısı değişti.",
                NotificationPriority.HIGH,
            ),
            "model_price_changed": (
                "Model fiyatı değişikliği gözlemlendi.",
                NotificationPriority.NORMAL,
            ),
            "report_completed": ("Doğrulanmış bilgi raporu hazır.", NotificationPriority.NORMAL),
            "evaluation_completed": (
                "Sentetik model değerlendirme raporu hazır.",
                NotificationPriority.NORMAL,
            ),
            "model_regression_detected": (
                "Karşılaştırılabilir model ölçümünde gerileme var.",
                NotificationPriority.HIGH,
            ),
            "provider_unavailable": ("Sağlayıcı erişilemiyor.", NotificationPriority.HIGH),
            "provider_recovered": (
                "Sağlayıcının erişilebilirliği doğrulandı.",
                NotificationPriority.HIGH,
            ),
            "quota_exhausted": ("Sağlayıcı kotası doldu.", NotificationPriority.NORMAL),
        }
        label, priority = labels.get(
            kind, ("Platform denetimi tamamlandı.", NotificationPriority.NORMAL)
        )
        return f"Ali, {label}", NotificationPriority.CRITICAL if critical else priority

    def platform_attachment(
        self, kind: str, run_id: UUID, owner: UUID
    ) -> tuple[ArtifactReference, ...]:
        if self.report is None or kind not in {"evaluation_completed", "report_completed"}:
            return ()
        try:
            return (self.report(run_id, owner),)
        except (ValueError, OSError, NotFound, Conflict):
            return ()

    def _research(self, context: CommandContext, command: Command) -> Reply:
        football = self.football
        if football is None or self.scheduler is None:
            return Reply("Futbol araştırması etkin değil.")
        owner = context.operator.id
        if self.scheduler.owner() != owner:
            return Reply("Futbol araştırması için yetkiniz yok.")
        name = command.name
        if name in {
            CommandName.FOOTBALLMISSING,
            CommandName.FOOTBALLRESEARCHSOURCES,
            CommandName.FOOTBALLDATASTATUS,
        }:
            return Reply("\n".join(football.data_research.lines(name.value)))
        if name == CommandName.FOOTBALLMODELS:
            return Reply(f"{MODEL_VERSION} · " + ", ".join(NAMES))
        if name == CommandName.FOOTBALLCOVERAGE:
            rows = football.research.rows(ResearchRequest())
            return Reply(
                "\n".join(
                    f"{key} · sezon {len({row.season for row in fixtures})} · kayıt {len(fixtures)}"
                    f" · sonuç {sum(row.result is not None for row in fixtures)}"
                    for key, fixtures in rows.items()
                )
            )
        if name in {CommandName.BACKTESTRESULTS, CommandName.FOOTBALLRESEARCH}:
            report = football.research.store.latest("evaluation")
            if not report:
                return Reply("Doğrulanmış araştırma raporu henüz yok.")
            lines = report[0].get("lines")
            return Reply("\n".join(str(line) for line in lines) if isinstance(lines, list) else "")
        if name == CommandName.PREDICTIONAUDIT:
            result = self.scheduler.control(
                "football_prediction_audit", "run", owner, context.inbox_id
            )
            return Reply(f"Denetim kuyruğa alındı: {result}", UUID(result))
        try:
            key, start, end = command.argument.split()
            data = ResearchRequest.model_validate({"competition": key, "start": start, "end": end})
            if key not in football.research.competitions:
                raise ValueError
        except ValueError:
            return Reply("Geçerli bir organizasyon ve kronolojik tarih aralığı belirtin.")
        workflow = (
            "football_statistical_modeling"
            if name == CommandName.MODELTRAIN
            else "football_backtesting"
        )
        run = self.runs.submit(
            StartRun(
                workflow_id=workflow,
                input=data.model_dump(mode="json"),
                idempotency_key=f"communication:{context.inbox_id}",
            ),
            actor=str(owner),
            owner_id=owner,
            origin_ref=context.inbox_id,
            correlation_id=context.correlation_id,
        )
        return Reply(f"Araştırma kuyruğa alındı: {run.id}", run.id)

    def _football(self, context: CommandContext, command: Command) -> Reply:
        if not self.football or not self.scheduler:
            return Reply("Futbol alanı etkin değil.")
        owner = context.operator.id
        if self.scheduler.owner() != owner:
            return Reply("Bu futbol alanı için yetkiniz yok.")
        schedules = {
            CommandName.FOOTBALLSYNC: "football_fixture",
            CommandName.FOOTBALLDIGEST: "football_digest",
        }
        name = command.name
        if name in schedules:
            result = self.scheduler.control(schedules[name], "run", owner, context.inbox_id)
            return Reply(f"Kuyruğa alındı: {result}", UUID(result))
        if name == CommandName.FOOTBALLQUALITY:
            run = self.scheduler.latest_report("football_data_audit", owner)
            if run and run.output:
                return Reply(json.dumps(run.output, ensure_ascii=False)[:3500], run.id)
            return Reply("Doğrulanmış futbol denetim raporu henüz yok.")
        records = self.football.records()
        summary = self.football.summary(records, self.football.current, "Futbol")
        stamp = summary.retrieved_at.isoformat() if summary.retrieved_at else "bilinmiyor"
        footer = f"\nKaynak: {summary.source or 'bekleniyor'} · son değişen kayıt: {stamp}"
        if name == CommandName.FOOTBALL:
            return Reply(
                f"{summary.season} · {summary.observed} maç · {summary.results} sonuç" + footer
            )
        lines = self.football.lines(name.value, command.argument)
        if name == CommandName.STANDINGS:
            lines.insert(0, "Kayıtlardan hesaplanan puan durumu. Resmî tablo doğrulanmadı.")
        return Reply("\n".join(lines) + footer)

    def _schedule(self, context: CommandContext, command: Command) -> Reply:
        scheduler = self.scheduler
        owner = context.operator.id
        if scheduler is None:
            return Reply("Zamanlayıcı etkin değil.")
        if scheduler.owner() != owner:
            return Reply("Bu zamanlayıcı için yetkiniz yok.")
        name = command.name
        if name == CommandName.SCHEDULES:
            return Reply(
                "\n".join(
                    scheduler.control(key, "read", owner, context.inbox_id)
                    for key in scheduler.plans
                )
            )
        if name in {CommandName.SYSTEMHEALTH, CommandName.EVALUATIONRESULTS}:
            workflow = "system_monitor" if name == CommandName.SYSTEMHEALTH else "model_evaluation"
            run = scheduler.latest_report(workflow, owner)
            if run is None:
                return Reply("Doğrulanmış uzman raporu henüz yok.")
            return Reply(f"{workflow}: {json.dumps(run.output, ensure_ascii=False)[:3500]}", run.id)
        actions = {
            CommandName.SCHEDULEPAUSE: "pause",
            CommandName.SCHEDULERESUME: "resume",
            CommandName.RUNNOW: "run",
            CommandName.MODELRESEARCH: "run",
            CommandName.EVALUATE: "run",
        }
        target = command.schedule or (
            "model_research" if name == CommandName.MODELRESEARCH else "model_evaluation"
        )
        action = actions.get(name, "read")
        result = scheduler.control(target, action, owner, context.inbox_id)
        return (
            Reply(f"Kuyruğa alındı: {result}", UUID(result)) if action == "run" else Reply(result)
        )

    def _intent_command(self, context: CommandContext, message: str, intent: Intent) -> Command:
        if len(message) > 850:
            raise InvalidCommand("İsteği 850 karakterden kısa ve tek işlem olarak gönderin.")
        if intent.identifier and intent.identifier.lower() not in message.lower():
            raise InvalidCommand("Çalıştırma kimliğini açıkça belirtir misiniz?")
        identifier = UUID(intent.identifier) if intent.identifier else None
        if intent.reference:
            if Capability.RUNS not in context.operator.capabilities:
                raise NotFound
            batch_correlations = {
                item.correlation_id
                for item in context.recent
                if item.direction == "inbound" and (item.content.text or "").startswith("/batch ")
            }
            for item in reversed(context.recent):
                if item.correlation_id in batch_correlations:
                    raise InvalidCommand(
                        "Bu istekte birden fazla iş olabilir. Çalıştırma kimliğini belirtin."
                    )
                if item.run_id:
                    identifier = item.run_id
                    break
            if identifier is None:
                owned = self.runs.owned_runs(context.operator.id)
                identifier = owned[0].id if owned else None
            if identifier is None:
                raise InvalidCommand("Önce hangi çalıştırmayı kastettiğinizi belirtin.")
        if intent.kind == "run":
            validate_submission(message, intent)
        return Command(
            name=CommandName(intent.kind),
            identifier=identifier,
            workflow=intent.workflow,
            payload=intent.input,
            limit=intent.count,
            today=intent.period == "today",
        )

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
        if name in RESEARCH_COMMANDS:
            return self._research(context, command)
        if name in FOOTBALL_COMMANDS:
            return self._football(context, command)
        if name in SCHEDULE_COMMANDS:
            return self._schedule(context, command)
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
            model = (
                f" Model (son kontrol): {self.interpreter.router.last_health}."
                if self.interpreter
                else ""
            )
            return Reply(f"Uygulama veritabanı erişilebilir. Yürütücü: {worker}.{provider}{model}")
        if name == CommandName.AGENTS:
            entries = []
            for agent in self.runs.agents()[: command.limit]:
                category = (
                    "uzman"
                    if any(p.startswith("platform:") for p in agent.permissions)
                    else "örnek"
                )
                status = "etkin" if agent.active else "devre dışı"
                entries.append(f"{agent.id}@{agent.version}: {category} · {status}")
            return Reply(f"Kayıtlı ajan sayısı: {len(self.runs.agents())}.\n" + "\n".join(entries))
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
        if name == CommandName.CAPABILITIES:
            return Reply(
                "İşlemler: "
                + ", ".join(
                    f"/{item}" for item, permission in CAPABILITIES.items() if permission in caps
                )
            )
        if name == CommandName.BATCHSTATUS and command.identifier:
            children = self.runs.owned_delegation(command.identifier, owner)
            return Reply(
                "\n".join(
                    f"{run.id} · {run.workflow_id} · {STATUS[run.status]}" for run in children
                )
            )
        if name == CommandName.BATCH and command.delegation:
            if any(
                task.workflow_id not in context.operator.workflows
                for task in command.delegation.tasks
            ):
                return Reply("Bu iş akışlarından en az biri için yetkiniz yok.")
            plan = prepare(self.runs, command.delegation, context.inbox_id, owner)
            children = self.runs.submit_plan(context.inbox_id, owner, context.correlation_id, plan)
            return Reply(
                f"İstek: {context.inbox_id}\n"
                + "\n".join(
                    f"{run.id} · {run.workflow_id} · {STATUS[run.status]}" for run in children
                )
            )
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
            reply = self._cost(owner)
            if self.interpreter:
                return replace(
                    reply,
                    text=reply.text
                    + "\n"
                    + self.interpreter.router.summary(
                        owner,
                        today=command.today,
                    ),
                )
            return reply
        if name in {
            CommandName.MODELS,
            CommandName.MODELSTATUS,
            CommandName.QUOTA,
            CommandName.MODELPERFORMANCE,
        }:
            if not self.interpreter:
                return Reply("Model yönlendiricisi etkin değil.")
            return Reply(self.interpreter.router.describe(name, owner))
        if name == CommandName.STYLE:
            try:
                style = ResponseStyle(command.argument)
            except ValueError:
                return Reply("Yanıt uzunluğu seçenekleri: concise, balanced, detailed.")
            label = {
                ResponseStyle.CONCISE: "kısa",
                ResponseStyle.BALANCED: "dengeli",
                ResponseStyle.DETAILED: "ayrıntılı",
            }[style]
            return Reply(f"Ali, {label} yanıt tercihin kaydedildi.", response_style=style)
        if name == CommandName.NOTIFICATIONS:
            if command.priority is not None:
                return Reply(
                    f"Bildirim alt sınırı: {command.priority.name}.", preference=command.priority
                )
            return Reply(f"Bildirim alt sınırı: {preference.name}.")
        if name == CommandName.REPORT and command.identifier is None:
            if self.report is None or self.scheduler is None or self.scheduler.owner() != owner:
                return Reply("Ali, bu sohbet için erişilebilir ayrıntılı futbol raporu yok.")
            reports = [
                latest
                for workflow in ("football_daily_research", "football_prospective_test")
                if (latest := self.scheduler.latest_report(workflow, owner)) is not None
                and (latest.output or {}).get("owner_messages")
            ]
            if not reports:
                return Reply("Ali, henüz erişilebilir bir ayrıntılı maç raporu yok.")
            recent = max(reports, key=lambda item: item.updated_at)
            return Reply(
                "Ali, son denetlenmiş futbol araştırmasının ayrıntıları.",
                recent.id,
                artifacts=(self.report(recent.id, owner),),
            )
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


def arithmetic_intent(message: str) -> Intent | None:
    text = " ".join(message.lower().split())
    integer = r"[+-]?[0-9]{1,12}"
    if len(text) > 400 or not re.fullmatch(
        rf"{integer}(?:(?:, *| ve | ){integer})+ (?:sayıları(?:nı)? )?"
        r"(?:topla(?:r mısın)?|toplamı nedir)[?.!]*",
        text,
    ):
        return None
    values: list[JsonValue] = [int(item) for item in re.findall(integer, text)]
    return Intent(kind="run", workflow="deterministic", input={"values": values})


def validate_submission(message: str, intent: Intent) -> None:
    # A model can classify an explicit request but cannot supply data for a write.
    arithmetic = arithmetic_intent(message)
    if arithmetic:
        if intent == arithmetic:
            return
    elif intent.workflow:
        name = re.escape(intent.workflow)
        match = re.fullmatch(
            rf"(?:{name}(?: akışını)? (?:başlat|çalıştır)|(?:başlat|çalıştır) {name})\s+(\{{.*\}})",
            message.strip(),
            flags=re.DOTALL,
        )
        if match:
            try:
                if json.loads(match[1]) == intent.input:
                    return
            except ValueError:
                pass
    raise InvalidCommand("Başlatılacak iş akışını ve girdiyi açıkça belirtin. /help")
