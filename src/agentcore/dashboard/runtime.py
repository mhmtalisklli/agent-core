import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

import psutil
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from agentcore.communication.models import AccountRow
from agentcore.dashboard.contracts import Health, Resource, SystemStatus
from agentcore.dashboard.read import ReadStore, Sample
from agentcore.providers.base import ProviderError
from agentcore.providers.catalog import ModelCatalog
from agentcore.providers.ollama import OllamaLLMProvider
from agentcore.settings import Settings


class Runtime:
    def __init__(
        self, store: ReadStore, settings: Settings, snapshot: Callable[[], dict[str, Any]]
    ) -> None:
        self.store, self.settings, self.snapshot = store, settings, snapshot
        self.started = datetime.fromtimestamp(psutil.Process().create_time(), UTC)
        self.sample: Sample[SystemStatus] = Sample(5)
        self.ollama: Sample[Health] = Sample(25)

    def model_catalogs(self) -> list[ModelCatalog]:
        results = []
        if self.settings.model_enabled:
            for path in (self.settings.model_catalog, self.settings.scheduler_cloud_catalog):
                if path:
                    try:
                        results.append(ModelCatalog.load(path))
                    except (ValueError, OSError):
                        continue
        return results

    def _ollama(self) -> Health:
        now = datetime.now(UTC)
        if not self.settings.model_enabled:
            return Health(id="ollama", state="disabled", observed_at=now)
        model = next(
            (
                item
                for catalog in self.model_catalogs()
                for item in catalog.models
                if item.provider == "ollama" and item.enabled
            ),
            None,
        )
        if model is None:
            return Health(id="ollama", state="unknown", observed_at=now)
        started = monotonic()
        try:
            asyncio.run(OllamaLLMProvider().revision(model.model, model.revision))
        except ProviderError:
            return Health(id="ollama", state="unavailable", observed_at=now, detail=model.model)
        return Health(
            id="ollama",
            state="healthy",
            observed_at=now,
            last_success=now,
            duration_ms=round((monotonic() - started) * 1000, 1),
            detail=model.model,
        )

    def status(self) -> SystemStatus:
        return self.sample.get(self._status)

    def _status(self) -> SystemStatus:
        now = datetime.now(UTC)
        snapshot = self.snapshot()
        scheduler_tick = snapshot.get("scheduler_tick_ms")
        worker_stamp = snapshot.get("worker_heartbeat")
        scheduler_stamp = snapshot.get("scheduler_heartbeat")
        schema, last_poll = None, None
        started = monotonic()
        try:
            with self.store.snapshot() as db:
                schema = db.scalar(text("SELECT version_num FROM alembic_version"))
                if self.settings.telegram_account_id:
                    last_poll = db.scalar(
                        select(AccountRow.last_poll_at).where(
                            AccountRow.id == self.settings.telegram_account_id,
                        )
                    )
            postgres = Health(
                id="postgresql",
                state="healthy",
                observed_at=now,
                last_success=now,
                duration_ms=round((monotonic() - started) * 1000, 1),
            )
        except SQLAlchemyError:
            postgres = Health(id="postgresql", state="unavailable", observed_at=now)
        if not self.settings.telegram_enabled:
            telegram = Health(id="telegram", state="disabled", observed_at=now)
        elif snapshot.get("connectivity") in {"disconnected", "degraded"}:
            telegram = Health(
                id="telegram", state="unavailable", observed_at=now, last_success=last_poll
            )
        elif not last_poll:
            telegram = Health(id="telegram", state="unknown", observed_at=now)
        else:
            fresh = (now - last_poll).total_seconds() <= max(
                90, self.settings.telegram_poll_timeout * 3
            )
            telegram = Health(
                id="telegram",
                state="healthy" if fresh and snapshot.get("communication_ready") else "stale",
                observed_at=now,
                last_success=last_poll,
            )

        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(str(Path.cwd()))
        return SystemStatus(
            sampled_at=now,
            started_at=self.started,
            uptime_seconds=int((now - self.started).total_seconds()),
            host_uptime_seconds=max(0, int(now.timestamp() - psutil.boot_time())),
            memory_bytes=memory.total,
            process_rss_bytes=psutil.Process().memory_info().rss,
            schema_revision=schema,
            scheduler_tick_ms=scheduler_tick,
            resources=[
                Resource(id="cpu", percent=psutil.cpu_percent(interval=0.08)),
                Resource(
                    id="memory",
                    percent=memory.percent,
                    used_bytes=memory.total - memory.available,
                    total_bytes=memory.total,
                ),
                Resource(
                    id="disk", percent=disk.percent, used_bytes=disk.used, total_bytes=disk.total
                ),
            ],
            services=[
                Health(
                    id="worker",
                    state="healthy" if snapshot.get("execution_ready") else "unavailable",
                    observed_at=now,
                    last_success=worker_stamp,
                ),
                Health(
                    id="scheduler",
                    state=(
                        "disabled"
                        if not self.settings.scheduler_enabled
                        else "healthy"
                        if snapshot.get("scheduler_ready")
                        else "unavailable"
                    ),
                    observed_at=now,
                    last_success=scheduler_stamp,
                    duration_ms=scheduler_tick,
                ),
                postgres,
                self.ollama.get(self._ollama),
                telegram,
            ],
        )
