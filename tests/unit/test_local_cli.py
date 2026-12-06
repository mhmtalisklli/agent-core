import os
import sys
from stat import S_IMODE
from types import SimpleNamespace

import pytest

from agentcore.local import cli
from agentcore.telegram.api import TelegramError, read_token
from agentcore.telegram.provider import BotIdentity

TOKEN = "123456:" + "x" * 25
BOT = BotIdentity(id=123456, username="synthetic_bot")


def test_setup_telegram_uses_hidden_input_and_private_storage(tmp_path, monkeypatch, capsys):
    runtime = tmp_path / "runtime"
    verified = []

    class API:
        def __init__(self, secret, **options):
            assert secret.get_secret_value() == TOKEN

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    def verify(api):
        verified.append(api)
        assert not runtime.exists()
        return BOT

    monkeypatch.setattr(cli, "RUNTIME", runtime)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda _: TOKEN)
    monkeypatch.setattr(
        cli,
        "local_settings",
        lambda **_: SimpleNamespace(telegram_connect_timeout=3, telegram_read_timeout=5),
    )
    monkeypatch.setattr(cli, "TelegramAPI", API)
    monkeypatch.setattr(cli, "verify_bot", verify)
    cli.setup_telegram()
    output = capsys.readouterr()
    assert len(verified) == 1
    assert "Verified @synthetic_bot" in output.out
    assert TOKEN not in output.out + output.err
    assert TOKEN not in (runtime / "telegram.env").read_text()
    assert read_token(runtime / "telegram.token").get_secret_value() == TOKEN
    assert S_IMODE((runtime / "telegram.token").stat().st_mode) == 0o600


def test_setup_and_pair_refuse_noninteractive_input(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    def prompt(_):
        pytest.fail("A secret prompt would echo on a noninteractive input")

    monkeypatch.setattr(cli.getpass, "getpass", prompt)
    with pytest.raises(RuntimeError, match="interactive"):
        cli.setup_telegram()
    with pytest.raises(RuntimeError, match="interactive"):
        cli.pair(["approval"])


def test_setup_failure_does_not_save_unverified_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RUNTIME", tmp_path / "uninitialized")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda _: TOKEN)
    monkeypatch.setattr(
        cli,
        "local_settings",
        lambda **_: SimpleNamespace(telegram_connect_timeout=3, telegram_read_timeout=5),
    )

    def unavailable(*_, **__):
        raise TelegramError("invalid_token")

    monkeypatch.setattr(cli, "TelegramAPI", unavailable)
    with pytest.raises(TelegramError, match="invalid_token"):
        cli.setup_telegram()
    assert not cli.RUNTIME.exists()
    assert TOKEN not in capsys.readouterr().out


@pytest.mark.parametrize(
    "query",
    [
        "postgresql://agentcore_runtime@127.0.0.1:5432/agentcore",
        "postgresql://agentcore_runtime@127.0.0.1:55432/other",
        "postgresql://agentcore_app@127.0.0.1:55432/agentcore",
        "postgresql://agentcore_runtime@localhost:55432/agentcore",
    ],
)
def test_cli_managed_database_refuses_unrelated_connection(query):
    with pytest.raises(ValueError, match="dedicated"):
        cli.managed_database(query, owner=False)


def test_stop_waits_for_owned_control_socket(monkeypatch, tmp_path):
    path = tmp_path / "service.sock"
    path.touch()
    calls = []
    monkeypatch.setattr(
        cli,
        "CONTROL",
        SimpleNamespace(socket_path=path, request=lambda action: calls.append(action) or {}),
    )

    def tick(_):
        calls.append("socket removed")
        path.unlink()

    monkeypatch.setattr(cli, "sleep", tick)
    monkeypatch.setattr(cli, "run_postgres", lambda action: calls.append(f"database:{action}"))
    cli.stop()
    assert calls == ["stop", "socket removed", "database:stop"]


def test_setup_pins_checkpointer_to_managed_owner_database(tmp_path, monkeypatch):
    url = "postgresql://agentcore_app@127.0.0.1:55432/agentcore"
    owner_config = tmp_path / "postgres.env"
    owner_config.write_text(f"AGENTCORE_DATABASE_URL={url}\n")
    os.chmod(owner_config, 0o600)
    monkeypatch.setattr(cli, "RUNTIME", tmp_path)
    monkeypatch.setenv("AGENTCORE_CHECKPOINT_DATABASE_URL", "postgresql://unrelated/checkpoints")
    operations = []
    monkeypatch.setattr(cli, "run_postgres", lambda action: operations.append(action))

    def run(args, *, env, check):
        assert check and env["AGENTCORE_CHECKPOINT_DATABASE_URL"] == url
        operations.append(args[2])

    monkeypatch.setattr(cli.subprocess, "run", run)
    cli.setup()
    assert operations == ["start", "alembic", "agentcore.cli", "grant-runtime"]
