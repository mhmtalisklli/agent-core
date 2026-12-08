import hashlib
import json
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from sqlalchemy.dialects.postgresql import insert

from agentcore.communication.contracts import ArtifactReference
from agentcore.communication.models import ArtifactRow
from agentcore.contracts import RunStatus
from agentcore.services.runs import Conflict, RunService

MAX_REPORT_SIZE = 1_048_576


class ArtifactStore:
    def __init__(self, root: Path, runs: RunService) -> None:
        self.root, self.runs = root, runs

    @contextmanager
    def _directory(self) -> Iterator[int]:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("Artifact directory must be private")
            yield fd
        finally:
            os.close(fd)

    def report(self, run_id: UUID, owner_id: UUID) -> ArtifactReference:
        run = self.runs.owned_run(run_id, owner_id)
        if run.status != RunStatus.SUCCEEDED or run.output is None:
            raise Conflict("Report requires a completed run")
        detailed = run.output.get("detail_messages")
        owner_pages = detailed or run.output.get("owner_messages")
        readable = (
            run.workflow_id
            in {"football_daily_research", "football_prospective_test", "football_performance"}
            and isinstance(owner_pages, list)
            and bool(owner_pages)
        )
        if readable and isinstance(owner_pages, list):
            body = "\n\n".join(page for page in owner_pages if isinstance(page, str))
            preserved, omitted, _ = body.partition("\nKanıta dayalı maç bağlamı\n")
            content = preserved.encode()
        else:
            content = json.dumps(
                {"run_id": str(run.id), "workflow": run.workflow_id, "output": run.output},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
        if len(content) > MAX_REPORT_SIZE:
            raise Conflict("Report exceeds the artifact size limit")
        artifact = ArtifactReference(
            id=uuid5(
                NAMESPACE_URL,
                f"agentcore:report:{owner_id}:{run_id}"
                + (
                    ":detail-v2"
                    if readable and omitted
                    else ":detail-v1"
                    if detailed and readable
                    else ":owner-v1"
                    if readable
                    else ""
                ),
            ),
            media_type="text/plain",
            display_name="futbol-arastirmasi.txt" if readable else f"agentcore-{run_id}.txt",
            size_bytes=len(content),
            run_id=run_id,
            operator_id=owner_id,
        )
        digest = hashlib.sha256(content).hexdigest()
        with self._directory() as folder:
            staging = f"{uuid4()}.tmp"
            fd = os.open(
                staging,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=folder,
            )
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(
                        staging,
                        f"{artifact.id}.blob",
                        src_dir_fd=folder,
                        dst_dir_fd=folder,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    if self._read(folder, artifact) != content:
                        raise Conflict("Existing report does not match verified output") from None
            finally:
                os.unlink(staging, dir_fd=folder)
        with self.runs.sessions.begin() as session:
            session.execute(
                insert(ArtifactRow)
                .values(
                    **artifact.model_dump(),
                    sha256=digest,
                )
                .on_conflict_do_nothing(index_elements=[ArtifactRow.id])
            )
        return artifact

    def read(self, artifact: ArtifactReference) -> bytes:
        with self.runs.sessions.begin() as session:
            row = session.get(ArtifactRow, artifact.id)
            if row is None or ArtifactReference.model_validate(row) != artifact:
                raise PermissionError("Artifact is not authorized")
            digest = row.sha256
        self.runs.owned_run(artifact.run_id, artifact.operator_id)
        if artifact.media_type != "text/plain":
            raise PermissionError("Unsupported media type")
        with self._directory() as folder:
            content = self._read(folder, artifact)
        if hashlib.sha256(content).hexdigest() != digest:
            raise PermissionError("Artifact integrity verification failed")
        return content

    @staticmethod
    def _read(folder: int, artifact: ArtifactReference) -> bytes:
        if not 0 <= artifact.size_bytes <= MAX_REPORT_SIZE:
            raise PermissionError("Artifact exceeds the size limit")
        fd = os.open(
            f"{artifact.id}.blob",
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=folder,
        )
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size_bytes:
                raise PermissionError("Invalid artifact file")
            blob = stream.read(MAX_REPORT_SIZE + 1)
            if len(blob) != artifact.size_bytes:
                raise PermissionError("Artifact changed while being read")
            return blob
