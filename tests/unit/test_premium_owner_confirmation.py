import sys
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from agentcore.local import cli, premium_program
from agentcore.providers.premium_budget import BudgetRejected


@pytest.mark.parametrize(
    ("arguments", "owner"),
    [(["status"], False), (["run", "architecture"], True), (["reconcile"], True)],
)
def test_only_local_premium_settlement_uses_the_database_owner(monkeypatch, arguments, owner):
    settings = Mock()
    monkeypatch.setattr(sys, "argv", ["agentcore", "premium", *arguments])
    monkeypatch.setattr(cli, "local_settings", settings)
    monkeypatch.setattr(cli, "handle_premium", lambda _args, _runtime, load: load())

    cli.main()

    settings.assert_called_once_with(owner=owner)


def test_macos_owner_confirmation_requires_authentication_and_exact_phrase(monkeypatch):
    plan_id = "a" * 64
    plan = Mock()
    plan.fingerprint.return_value = plan_id
    plan.outline.return_value = {"plan": plan_id}
    settings = Mock(operator_token=SecretStr("A" * 43))
    authenticate = Mock(side_effect=BudgetRejected("macos_owner_authentication_required"))
    answer = Mock(return_value="y")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(premium_program, "authenticate_macos_owner", authenticate)
    monkeypatch.setattr("builtins.input", answer)

    with pytest.raises(BudgetRejected, match="macos_owner_authentication_required"):
        premium_program.confirm(plan, plan_id, settings, macos_owner=True)
    answer.assert_not_called()

    authenticate.side_effect = None
    with pytest.raises(BudgetRejected, match="owner_confirmation_required"):
        premium_program.confirm(plan, plan_id, settings, macos_owner=True)

    answer.return_value = "AUTHORIZE " + plan_id[:12]
    premium_program.confirm(plan, plan_id, settings, macos_owner=True)


def test_local_operator_key_handles_paste_whitespace_and_rejects_incorrect_input(monkeypatch):
    plan_id = "b" * 64
    plan = Mock()
    plan.fingerprint.return_value = plan_id
    plan.outline.return_value = {"plan": plan_id}
    value = "x" * 43
    settings = Mock(operator_token=SecretStr(value))
    key_input = Mock(side_effect=["yanlış", " " + value + "\t"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(premium_program.getpass, "getpass", key_input)
    monkeypatch.setattr("builtins.input", lambda _: "AUTHORIZE " + plan_id[:12])

    with pytest.raises(BudgetRejected, match="operator_authentication_required"):
        premium_program.confirm(plan, plan_id, settings)
    premium_program.confirm(plan, plan_id, settings)
