import asyncio
from datetime import timedelta

import httpx
import pytest

from agentcore.providers.base import DataClass, ProviderError, ProviderRequest
from agentcore.providers.cloud import CloudProvider
from agentcore.providers.eligibility import (
    Eligibility,
    revoke_attestation,
    save_attestation,
    status,
)
from agentcore.security.secret_files import read_private_key


def test_owner_attestation_expiry_key_change_and_revocation(tmp_path):
    key = tmp_path / "gemini"
    key.write_bytes(b"x" * 32)
    key.chmod(0o600)
    verification = save_attestation("gemini", key)
    assert status("gemini", key, read_private_key(key)) == Eligibility.OWNER_VERIFIED
    assert (
        status("gemini", key, read_private_key(key), verification.expires_at) == Eligibility.EXPIRED
    )
    assert (
        status(
            "gemini", key, read_private_key(key), verification.verified_at - timedelta(seconds=1)
        )
        == Eligibility.EXPIRED
    )
    revoke_attestation(key)
    assert status("gemini", key, read_private_key(key)) == Eligibility.REVOKED
    key.write_bytes(b"y" * 32)
    assert status("gemini", key, read_private_key(key)) == Eligibility.UNVERIFIED


@pytest.mark.parametrize(
    "provider,model",
    [
        ("gemini", "gemini-3.8-flash"),
        ("groq", "openai/gpt-oss-20b"),
    ],
)
def test_owner_verification_allows_only_reviewed_synthetic_inference(tmp_path, provider, model):
    key = tmp_path / provider
    key.write_bytes(b"z" * 32)
    key.chmod(0o600)
    save_attestation(provider, key)
    hits = []

    def respond(request):
        hits.append(request.method)
        assert request.method == "POST"
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"answer":7}'}]}}]}
            if provider == "gemini"
            else {"choices": [{"message": {"content": '{"answer":7}'}}]},
        )

    adapter = CloudProvider(provider, key, httpx.MockTransport(respond))
    data = ProviderRequest(
        model=model,
        model_version="unversioned",
        prompt_version="test",
        schema_={"type": "object"},
    )
    with pytest.raises(ProviderError, match="unauthorized"):
        asyncio.run(adapter.generate(data))
    with pytest.raises(ProviderError, match="unauthorized"):
        asyncio.run(
            adapter.generate(
                data.model_copy(update={"data_class": DataClass.SYNTHETIC, "model": "unknown-paid"})
            )
        )
    synthetic = data.model_copy(update={"data_class": DataClass.SYNTHETIC})
    assert asyncio.run(adapter.generate(synthetic)).content == {"answer": 7}
    assert hits == ["POST"]
