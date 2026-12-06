from uuid import uuid4

import pytest
from pydantic import ValidationError

from agentcore.communication.contracts import ArtifactReference, OperatorBinding, OperatorIdentity
from agentcore.master.commands import CommandName, InvalidCommand, parse


@pytest.mark.parametrize(
    "text",
    [
        "/run document []",
        '/run document {"text":NaN}',
        "/run deterministic",
        "/status secret text",
        "/approve invalid",
        "/notifications denied",
        "/sh something",
    ],
)
def test_invalid_command_inputs_are_rejected_without_echo(text):
    with pytest.raises(InvalidCommand) as fault:
        parse(text)
    assert "secret text" not in str(fault.value)


def test_parse_typed_workflow_and_natural_text():
    command = parse('/run document {"text": "sentetik metin"}')
    assert command.name == CommandName.RUN
    assert command.workflow == "document"
    assert command.payload == {"text": "sentetik metin"}
    assert parse("Bir iş akışı başlat") is None


def test_identity_and_artifact_constraints():
    assert not OperatorIdentity(display_name="Example").capabilities
    with pytest.raises(ValidationError):
        OperatorBinding(
            account_id=uuid4(),
            operator_id=uuid4(),
            sender_id="",
            recipient_id="example",
            private=False,
        )
    with pytest.raises(ValidationError):
        ArtifactReference(
            id=uuid4(),
            media_type="text/plain",
            display_name="../example",
            size_bytes=100,
            run_id=uuid4(),
            operator_id=uuid4(),
        )
