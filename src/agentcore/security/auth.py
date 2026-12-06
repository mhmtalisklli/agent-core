from secrets import compare_digest

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import SecretStr


def authorize(credentials: HTTPAuthorizationCredentials | None, token: SecretStr) -> str:
    if credentials is None or not compare_digest(
        credentials.credentials.encode(), token.get_secret_value().encode()
    ):
        raise HTTPException(401, "Operator authentication required", {"WWW-Authenticate": "Bearer"})
    return "local-operator"
