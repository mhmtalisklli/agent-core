"""Owner-scoped read tools built on existing Master Agent services."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy import func, select

from agentcore.communication.contracts import Capability
from agentcore.communication.models import ConditionWatchRow, FollowUpRow
from agentcore.contracts import TERMINAL_STATUSES
from agentcore.master.conversation import Topic
from agentcore.master.dialogue import ReadTool, ToolCall
from agentcore.platform.models import ScheduleRow

if TYPE_CHECKING:
    from agentcore.master.service import CommandContext, MasterAgent


def catalog(master: MasterAgent, context: CommandContext) -> dict[str, ReadTool]:
    owner = context.operator.id
    scheduler = master.scheduler
    football = master.football

    def inventory(call: ToolCall) -> str:
        agents = master.runs.agents()
        active = sum(item.active for item in agents)
        labels = [agent.id.replace("_", " ") for agent in agents if agent.active][: call.limit]
        return f"{active} etkin ajan, {len(agents)} kayıt. Örnek görevler: " + ", ".join(labels)

    def recent_runs(call: ToolCall, *, pending: bool = False) -> str:
        from agentcore.master.service import STATUS

        if call.reference == "recent":
            inbound = {
                item.correlation_id for item in context.recent if item.direction == "inbound"
            }
            previous = next(
                (
                    item
                    for item in reversed(context.recent)
                    if item.run_id and item.correlation_id in inbound
                ),
                None,
            )
            if previous is None or previous.run_id is None:
                return "Ali, hangi işi kastettiğini netleştirebilir misin?"
            linked = {
                item.run_id
                for item in context.recent
                if item.run_id and item.correlation_id == previous.correlation_id
            }
            if len(linked) != 1 or any(
                item.correlation_id == previous.correlation_id
                and (item.content.text or "").lstrip().startswith("/batch ")
                for item in context.recent
            ):
                return "Ali, önceki istekte birden fazla iş var. Hangisine bakalım?"
            run = master.runs.owned_run(previous.run_id, owner)
            return f"Ali, sözünü ettiğin iş {STATUS[run.status]}."
        runs = master.runs.owned_runs(owner)
        if pending:
            runs = [run for run in runs if run.status not in TERMINAL_STATUSES]
        selected = runs[: call.limit]
        counts = Counter(STATUS[run.status] for run in selected)
        if not counts:
            return "Eşleşen iş kaydı yok."
        return " · ".join(f"{label}: {count}" for label, count in counts.items())

    def schedules(_: ToolCall) -> str:
        with master.runs.sessions() as db:
            counts = dict(
                db.execute(
                    select(ScheduleRow.paused, func.count()).group_by(ScheduleRow.paused)
                ).all()
            )
        return f"{counts.get(False, 0)} zamanlama etkin, {counts.get(True, 0)} duraklatılmış."

    def subscriptions(_: ToolCall) -> str:
        with master.runs.sessions() as db:
            count = db.scalar(
                select(func.count())
                .select_from(FollowUpRow)
                .where(
                    FollowUpRow.conversation_id == context.conversation.id,
                    FollowUpRow.expires_at > datetime.now(UTC),
                    FollowUpRow.resolved_at.is_(None),
                )
            )
            conditions = db.scalar(
                select(func.count())
                .select_from(ConditionWatchRow)
                .where(
                    ConditionWatchRow.conversation_id == context.conversation.id,
                    ConditionWatchRow.expires_at > context.now,
                    ConditionWatchRow.resolved_at.is_(None),
                )
            )
        return f"{count or 0} etkin çalıştırma ve {conditions or 0} koşul takibi var."

    def quotas(_: ToolCall) -> str:
        if master.interpreter is None:
            return "Model yönlendiricisi hazır değil."
        settings = master.interpreter.router.settings
        return (
            f"Günlük token tavanı {settings.model_daily_tokens}, "
            f"aylık {settings.model_monthly_tokens}. Günlük ve aylık harcama sınırı 0 USD."
        )

    def coverage(_: ToolCall) -> str:
        assert football is not None
        summary = football.summary(football.records(), football.current, "Futbol")
        return (
            f"{summary.season} sezonunda {len(football.enabled)} organizasyon etkin. "
            f"Kapsamda {summary.observed} maç ve {summary.results} sonuç kaydı var."
        )

    def match_research(call: ToolCall) -> str:
        assert scheduler is not None and football is not None
        for name in ("football_daily_research", "football_prospective_test"):
            workflow = scheduler.latest_report(name, owner)
            saved = (
                football.daily_research.saved_report(workflow, context.now) if workflow else None
            )
            if saved:
                title = (
                    "Gerçek fikstürlerle maç öncesi deneme"
                    if saved.mode == "prospective_test"
                    else "Günlük maç öncesi araştırma"
                )
                pairs = ", ".join(" – ".join(row.opposition) for row in saved.rows[: call.limit])
                projected = sum(bool(row.probabilities) for row in saved.rows)
                predictions = (
                    f"{projected} maçın maç öncesi olasılık hesabı kayıtlı."
                    if projected
                    else "Bu kayıtta olasılık hesabı yayımlanan maç yok."
                )
                return (
                    f"{title}: {len(saved.rows)} maç denetlendi. {predictions} Eşleşmeler: {pairs}."
                )
        return "Bugün için doğrulanmış maç raporu bulunamadı."

    tools = {
        "health": ReadTool(
            "Veritabanı ve yürütücü sağlığı",
            Capability.STATUS,
            lambda _: master._converse(context, Topic.HEALTH).text,
        ),
        "agents": ReadTool("Etkin ajanlar ve sorumluluklar", Capability.AGENTS, inventory),
        "workflow_status": ReadTool(
            "İşlerin durumu; recent önceki başvuru", Capability.RUNS, recent_runs
        ),
        "pending": ReadTool(
            "Kuyrukta veya onay bekleyen işler",
            Capability.RUNS,
            lambda call: recent_runs(call, pending=True),
        ),
        "activity": ReadTool(
            "Bugünkü doğrulanmış iş özeti",
            Capability.RUNS,
            lambda _: master.activity(owner, context.now),
        ),
        "errors": ReadTool(
            "Yakın iş hataları",
            Capability.RUNS,
            lambda _: master._converse(context, Topic.ERROR).text,
        ),
        "models": ReadTool(
            "Yerel model ve son sağlık ölçümü",
            Capability.USAGE,
            lambda _: master._converse(context, Topic.MODELS).text,
        ),
        "quotas": ReadTool("Model ve API kotaları", Capability.USAGE, quotas),
        "subscriptions": ReadTool(
            "Bu sohbetin bildirim takipleri", Capability.NOTIFICATIONS, subscriptions
        ),
        "decisions": ReadTool(
            "Kalıcı proje kararları: gizlilik, ücretsiz kullanım ve onay",
            Capability.STATUS,
            lambda _: (
                "Özel sohbet yerelde kalır. Harici ücret bütçesi sıfırdır. "
                "Riskli işlemler açık onay gerektirir."
            ),
        ),
    }
    if scheduler and scheduler.owner() == owner:
        tools["scheduler"] = ReadTool(
            "Etkin ve duraklatılmış zamanlamalar", Capability.RUNS, schedules
        )
        if football:
            tools.update(
                {
                    "acquisition": ReadTool(
                        "Maç verisi alım durumu ve kullanılan kota",
                        Capability.RUNS,
                        lambda _: master._converse(context, Topic.DATA).text,
                    ),
                    "coverage": ReadTool(
                        "Futbol organizasyonları ve maç verisi kapsamı", Capability.RUNS, coverage
                    ),
                    "match_research": ReadTool(
                        "Bugün incelenen maçlar, denetim ve olasılık sayısı",
                        Capability.RUNS,
                        match_research,
                        authoritative=True,
                    ),
                    "match_report": ReadTool(
                        "Denetlenmiş maç adları ve olasılık raporu",
                        Capability.RUNS,
                        lambda _: master._converse(context, Topic.FOOTBALL).text,
                        authoritative=True,
                    ),
                    "evaluation": ReadTool(
                        "Gerçek sonuçlarla ölçülmüş tahmin performansı",
                        Capability.RUNS,
                        lambda _: master._converse(context, Topic.PERFORMANCE).text,
                    ),
                    "experiments": ReadTool(
                        "Korner ve diğer tarihsel sayım deneyleri",
                        Capability.RUNS,
                        lambda _: master._converse(context, Topic.CORNERS).text,
                    ),
                    "research_limits": ReadTool(
                        "Poisson yönteminin ve uzman bağlamının sınırları",
                        Capability.RUNS,
                        lambda _: (
                            "Poisson temeli gol sayılarını bağımsız varsayar. "
                            "Kadro, sakatlık, ceza ve taktik doğrulanmadığında kapsam sınırlıdır."
                        ),
                    ),
                }
            )
    return tools
