from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest

from agentcore.local.control import Control, private_directory


def test_private_socket_status_and_shutdown():
    with TemporaryDirectory(dir="/tmp") as root:
        path = Path(root)
        first = Control(path)
        stop = Event()
        assert first.request("status") is None
        with first.serve(stop, lambda: {"status": "running"}):
            assert first.request("status") == {"status": "running"}
            with pytest.raises(RuntimeError, match="already running"):
                with Control(path).serve(Event(), dict):
                    pytest.fail("Two services own the same socket")
            assert first.request("stop") == {"status": "stopping"}
            assert stop.wait(1)
        assert not first.socket_path.exists()


def test_never_replaces_unrelated_socket_path(tmp_path):
    control = Control(tmp_path / "private")
    private_directory(control.directory)
    control.socket_path.write_text("unrelated file")
    with pytest.raises(PermissionError, match="unrelated"):
        with control.serve(Event(), dict):
            pytest.fail("An unrelated path was replaced")
    assert control.socket_path.read_text() == "unrelated file"
