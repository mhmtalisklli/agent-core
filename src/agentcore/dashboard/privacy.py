import re
from urllib.parse import urlsplit, urlunsplit

from pydantic import JsonValue

PRIVATE_KEY = re.compile(
    r"token|secret|password|credential|authorization|api.?key|\bdsn\b|(?:request|response)_body|"
    r"conversation_id|operator_id|chat_id|user_id|header|cookie|traceback|reasoning|thought|"
    r"(?:^|_)(?:prompt|messages|content|text|document|note|error_detail|chat)(?:_|$)",
    re.I,
)
PRIVATE_VALUE = re.compile(
    r"\b\d{6,12}:[A-Za-z0-9_-]{20,}\b|\b(?:sk|AIza|gsk|gh[pousr])[_-]?[A-Za-z0-9_-]{20,}\b|"
    r"\bBearer\s+[^\s,;]+|\b(?:postgres(?:ql)?|redis|mysql)(?:\+\w+)?://\S+|"
    r"(?:api.?key|password|authorization|secret|token)\s*[:=]\s*[^\s,;]+",
    re.I,
)
URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.I)


def clean_url(raw: str) -> str:
    try:
        value = urlsplit(raw)
    except ValueError:
        return "[redacted]"
    if value.username or value.password or value.scheme not in {"https", "http"}:
        return "[redacted]"
    # Provider URL paths can include credentials. Provenance needs the host and source ID.
    return urlunsplit((value.scheme, value.netloc, "", "", ""))


def safe_text(value: str) -> str:
    redacted = PRIVATE_VALUE.sub("[redacted]", value)
    return URL_PATTERN.sub(lambda match: clean_url(match[0]), redacted)[:400]


def safe_json(value: object, *, depth: int = 0) -> JsonValue:
    if depth >= 6:
        return None
    if isinstance(value, dict):
        return {
            safe_text(key): safe_json(item, depth=depth + 1)
            for key, item in list(value.items())[:80]
            if isinstance(key, str) and not PRIVATE_KEY.search(key)
        }
    if isinstance(value, list | tuple):
        return [safe_json(item, depth=depth + 1) for item in value[:50]]
    if isinstance(value, str):
        return safe_text(value)
    return value if isinstance(value, int | float | bool) or value is None else None
