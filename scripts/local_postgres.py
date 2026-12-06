"""Manage the PostgreSQL cluster dedicated to this checkout."""

import argparse
import os
import secrets
import shutil
import subprocess
from pathlib import Path

import psycopg
from psycopg import sql

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".agentcore"
DATA = RUNTIME / "postgres"
SOCKET = RUNTIME / "socket"
ENV = RUNTIME / "postgres.env"
MARKER = RUNTIME / "managed-v1"
PORT = 55432
DATABASES = {"agentcore": "agentcore_app", "agentcore_test": "agentcore_test"}
ADMIN = "agentcore_admin"


def executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SystemExit(f"PostgreSQL binary is missing: {name}")
    return path


def control(*args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([executable("pg_ctl"), "-D", str(DATA), *args], check=check)


def store_environment() -> None:
    if ENV.exists():
        return
    app_password, test_password, token = (secrets.token_urlsafe(32) for _ in range(3))
    lines = [
        f"AGENTCORE_DATABASE_URL=postgresql://agentcore_app:{app_password}"
        f"@127.0.0.1:{PORT}/agentcore",
        f"AGENTCORE_TEST_DATABASE_URL=postgresql://agentcore_test:{test_password}"
        f"@127.0.0.1:{PORT}/agentcore_test",
        f"AGENTCORE_OPERATOR_TOKEN={token}",
        "",
    ]
    with open(ENV, "x", opener=private_file) as stream:
        stream.write("\n".join(lines))


def private_file(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def provision() -> None:
    values = dict(line.split("=", 1) for line in ENV.read_text().splitlines() if line)
    from urllib.parse import urlsplit

    with psycopg.connect(
        host=str(SOCKET),
        port=PORT,
        user=ADMIN,
        dbname="postgres",
        autocommit=True,
        connect_timeout=5,
    ) as conn:
        for database, role in DATABASES.items():
            key = (
                "AGENTCORE_DATABASE_URL"
                if database == "agentcore"
                else "AGENTCORE_TEST_DATABASE_URL"
            )
            password = urlsplit(values[key] or "").password
            if not password:
                raise SystemExit("Managed database credentials are unavailable")
            if conn.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)).fetchone() is None:
                conn.execute(
                    sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                        sql.Identifier(role), sql.Literal(password)
                    )
                )
            if (
                conn.execute("SELECT 1 FROM pg_database WHERE datname=%s", (database,)).fetchone()
                is None
            ):
                conn.execute(
                    sql.SQL("CREATE DATABASE {} OWNER {}").format(
                        sql.Identifier(database), sql.Identifier(role)
                    )
                )
            conn.execute(
                sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(
                    sql.Identifier(database)
                )
            )
        for database in ("postgres", "template1"):
            conn.execute(
                sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(
                    sql.Identifier(database)
                )
            )


def grant_runtime() -> None:
    if not MARKER.exists() or control("status", check=False).returncode != 0:
        raise SystemExit("Start the checkout-owned PostgreSQL cluster first")
    from urllib.parse import urlsplit

    role = "agentcore_runtime"
    path = RUNTIME / "runtime.env"
    if not path.exists():
        with open(path, "x", opener=private_file) as stream:
            stream.write(
                f"AGENTCORE_DATABASE_URL=postgresql://{role}:{secrets.token_urlsafe(32)}"
                f"@127.0.0.1:{PORT}/agentcore\n"
            )
    password = urlsplit(path.read_text().strip().partition("=")[2]).password
    if not password:
        raise SystemExit("Managed runtime credentials are unavailable")
    with psycopg.connect(
        host=str(SOCKET),
        port=PORT,
        user=ADMIN,
        dbname="agentcore",
        connect_timeout=5,
    ) as conn:
        if conn.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)).fetchone() is None:
            conn.execute(
                sql.SQL("CREATE ROLE agentcore_runtime LOGIN PASSWORD {}").format(
                    sql.Literal(password)
                )
            )
        conn.execute("REVOKE TEMP ON DATABASE agentcore FROM PUBLIC")
        conn.execute("GRANT CONNECT ON DATABASE agentcore TO agentcore_runtime")
        conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        conn.execute("GRANT USAGE ON SCHEMA public TO agentcore_runtime")
        conn.execute(
            "GRANT SELECT, INSERT, UPDATE ON workflow_runs, execution_attempts, approval_requests,"
            " checkpoints, checkpoint_blobs, checkpoint_writes TO agentcore_runtime"
        )
        conn.execute("GRANT SELECT, INSERT ON run_events, provider_usage TO agentcore_runtime")
        conn.execute("GRANT USAGE ON SEQUENCE run_events_id_seq TO agentcore_runtime")
    print("Runtime grants applied. Source .agentcore/runtime.env after postgres.env.")


def start() -> None:
    RUNTIME.mkdir(mode=0o700, exist_ok=True)
    SOCKET.mkdir(mode=0o700, exist_ok=True)
    if not MARKER.exists():
        if DATA.exists():
            raise SystemExit("Refusing to manage an existing unmarked PostgreSQL data directory")
        subprocess.run(
            [
                executable("initdb"),
                "-D",
                str(DATA),
                "-U",
                ADMIN,
                "--auth-local=peer",
                "--auth-host=scram-sha-256",
                "--locale=C",
                "--encoding=UTF8",
            ],
            check=True,
        )
        with (DATA / "pg_ident.conf").open("a") as stream:
            import pwd

            username = pwd.getpwuid(os.getuid()).pw_name
            if not username.replace("_", "").replace("-", "").isalnum():
                raise SystemExit("Unsupported OS account name for PostgreSQL peer mapping")
            stream.write(f'\nagentcore_owner "{username}" "{ADMIN}"\n')
        (DATA / "pg_hba.conf").write_text(
            "local all agentcore_admin peer map=agentcore_owner\n"
            "host all all 127.0.0.1/32 scram-sha-256\n"
        )
        with (DATA / "postgresql.conf").open("a") as stream:
            socket = str(SOCKET).replace("\\", "\\\\").replace("'", "''")
            stream.write(
                f"\nport = {PORT}\nlisten_addresses = '127.0.0.1'\n"
                f"unix_socket_directories = '{socket}'\n"
                "shared_buffers = '32MB'\nmax_connections = 20\ntimezone = 'UTC'\n"
            )
        MARKER.touch()
    store_environment()
    if control("status", check=False).returncode != 0:
        control("-l", str(RUNTIME / "postgres.log"), "-w", "start")
    provision()
    print("AgentCore PostgreSQL is ready. Source .agentcore/postgres.env to use it.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["start", "stop", "grant-runtime"])
    command = parser.parse_args().command
    if command == "start":
        start()
    elif command == "grant-runtime":
        grant_runtime()
    elif MARKER.exists() and control("status", check=False).returncode == 0:
        control("-m", "fast", "-w", "stop")


if __name__ == "__main__":
    main()
