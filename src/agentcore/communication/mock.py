from collections import deque
from uuid import uuid4

from agentcore.communication.contracts import (
    CommunicationAccount,
    DeliveryOutcome,
    InboundMessage,
    MessageContent,
    MessageDeliveryResult,
    OutboundMessage,
)


class MockCommunicationProvider:
    def __init__(self, account: CommunicationAccount) -> None:
        self.account = account
        self.incoming: list[InboundMessage] = []
        self.delivered: list[OutboundMessage] = []
        self.results: deque[MessageDeliveryResult] = deque()

    def inject(
        self,
        sender: str,
        recipient: str,
        content: MessageContent | None,
        *,
        external_id: str | None = None,
        private: bool = True,
    ) -> InboundMessage:
        message = InboundMessage(
            account_id=self.account.id,
            external_id=external_id or str(uuid4()),
            cursor=str(len(self.incoming) + 1),
            sender_id=sender,
            recipient_id=recipient,
            private=private,
            content=content,
        )
        self.incoming.append(message)
        return message

    def receive(self, cursor: str | None, limit: int) -> list[InboundMessage]:
        start = int(cursor or "0")
        return self.incoming[start : start + limit]

    def deliver(self, message: OutboundMessage) -> MessageDeliveryResult:
        result = (
            self.results.popleft()
            if self.results
            else MessageDeliveryResult(
                outcome=DeliveryOutcome.ACCEPTED,
                external_id=str(uuid4()),
            )
        )
        if result.outcome == DeliveryOutcome.ACCEPTED:
            self.delivered.append(message)
        return result
