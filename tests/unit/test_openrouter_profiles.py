import asyncio
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from agentcore.local.openrouter_profiles import (
    BACKUP,
    FREE,
    PREMIUM,
    migrate_funded_key,
    store_profile,
)
from agentcore.providers.base import DataClass, ProviderRequest
from agentcore.providers.cloud import CloudProvider
from agentcore.security.secret_files import isolated_openrouter_key, read_private_key, same_key


def synthetic(name: str) -> SecretStr:
    return SecretStr(f"isolated-synthetic-{name}-credential")


def protect(directory: Path, name: str, token: SecretStr) -> None:
    from agentcore.local.control import replace_private

    replace_private(directory / name, token.get_secret_value().encode())


def test_migrate_funded_profile_without_replacing_an_independent_key(tmp_path):
    directory = tmp_path / "model-keys"
    funded, previous = synthetic("funded"), synthetic("previous")
    store_profile(directory, FREE, funded)
    protect(directory, BACKUP, previous)
    with pytest.raises(ValueError, match="changed during verification"):
        migrate_funded_key(directory, previous)
    assert migrate_funded_key(directory, funded) is True
    assert same_key(isolated_openrouter_key(directory / FREE, premium=False), previous)
    assert same_key(isolated_openrouter_key(directory / PREMIUM, premium=True), funded)
    for name in (FREE, PREMIUM):
        assert (directory / name).stat().st_mode & 0o077 == 0


def test_same_key_is_neither_installed_nor_accepted_for_both_profiles(tmp_path):
    directory = tmp_path / "model-keys"
    key = synthetic("duplicate")
    store_profile(directory, PREMIUM, key)
    with pytest.raises(ValueError, match="separate keys"):
        store_profile(directory, FREE, key)
    assert not (directory / FREE).exists()
    protect(directory, FREE, key)
    for name, premium in ((FREE, False), (PREMIUM, True)):
        with pytest.raises(ValueError, match="separate keys"):
            isolated_openrouter_key(directory / name, premium=premium)


def test_verified_free_credential_stays_pinned_through_rotation(tmp_path):
    directory = tmp_path / "model-keys"
    before, after = synthetic("first"), synthetic("second")
    store_profile(directory, FREE, before)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {before.get_secret_value()}"
        calls.append(request.method)
        if request.url.path == "/api/v1/key":
            store_profile(directory, FREE, after)
            return httpx.Response(200, json={"data": {"is_free_tier": True}})
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "test/model:free",
                            "supported_parameters": ["structured_outputs"],
                            "pricing": {"prompt": "0", "completion": "0"},
                        }
                    ]
                },
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}], "usage": {"cost": 0}}
        )

    provider = CloudProvider("openrouter", directory / FREE, httpx.MockTransport(handler))
    request = ProviderRequest(
        model="test/model:free",
        model_version="unversioned",
        prompt_version="synthetic",
        data_class=DataClass.SYNTHETIC,
    )
    assert asyncio.run(provider.generate(request)).content == {"text": "ok"}
    assert calls == ["GET", "GET", "POST"]
    assert same_key(read_private_key(directory / FREE), after)
