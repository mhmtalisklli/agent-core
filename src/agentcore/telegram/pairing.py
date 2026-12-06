import hmac
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from uuid import UUID

from agentcore.communication.contracts import InboundMessage


@dataclass
class PairingChallenge:
    account_id: UUID
    clock: Callable[[], float] = monotonic
    ttl: float = 180
    phrase: str = field(init=False, repr=False)
    deadline: float = field(init=False)
    candidate: tuple[str, str] | None = field(default=None, init=False, repr=False)
    consumed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.phrase = "pair-" + secrets.token_urlsafe(24)
        self.deadline = self.clock() + self.ttl

    def is_challenge(self, message: InboundMessage) -> bool:
        value = message.content.text if message.content else None
        return bool(value and value.isascii() and hmac.compare_digest(value, self.phrase))

    def observe(self, message: InboundMessage) -> None:
        if (
            self.consumed
            or self.candidate
            or self.clock() >= self.deadline
            or message.account_id != self.account_id
            or not message.private
            or message.sender_id != message.recipient_id
            or not message.sender_id.isascii()
            or not message.sender_id.isdecimal()
            or not message.content
            or message.content.action_id is not None
        ):
            return
        if self.is_challenge(message):
            self.candidate = (message.sender_id, message.recipient_id)

    def confirm(self, accepted: bool) -> tuple[str, str]:
        if self.consumed:
            raise ValueError("Pairing challenge was already consumed")
        self.consumed = True
        if not accepted or self.clock() >= self.deadline or not self.candidate:
            raise ValueError("Pairing was declined or expired")
        return self.candidate
