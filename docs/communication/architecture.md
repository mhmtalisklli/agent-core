# Persistent communication architecture

```mermaid
flowchart LR
    Owner["Owner through mock transport"] <-->|"inbound and outbound"| Provider["CommunicationProvider"]
    Provider --> Inbox["Inbox + account cursor"]
    Binding["Provisioned private binding"] --> Inbox
    Inbox --> Master["Master Agent / typed command routing"]
    Master --> Runs["AgentCore RunService"]
    Runs --> Worker["Execution worker and specialized agents"]
    Worker --> Events["Verified execution records"]
    Events --> Projector["Master notification projection"]
    Master --> History["Bounded authorized conversation history"]
    Master --> Outbox["Durable outbox"]
    Projector --> Outbox
    Outbox --> Delivery["Classified delivery attempts"]
    Delivery --> Provider
```

The Master Agent is the only owner-facing decision point. The transport passes authenticated
identity metadata to the inbox and handles delivery receipts. Operator capabilities are
checked separately at the command boundary, and run ownership is immutable at submission.
Only the communication layer resolves a provider recipient. The existing loopback REST API
remains the internal diagnostics and integration surface.

A locally created conversation represents one private sender/recipient binding and its
canonical operator. Inbound and outbound records share the message table with independent
state machines and deduplication namespaces. The sequence key supports capped pagination.
Accepted command context loads at most 12 earlier processed or acknowledged messages.
Conversation data and private identifiers stay in the local database. The database stores
authorized message bodies in plaintext under database access controls. There is no automatic
retention or deletion policy for this data.

The account cursor and each inbound receipt commit together. Rejected input retains minimal
receipt metadata. Execution origin links to the inbox ID, so an event can be projected even
when a command commits its workflow before an interrupted inbox reply. Notification deduplication
uses stable event IDs rather than relying on a high-water mark that could skip late commits.

One advisory-lock holder per communication account processes inbox and outbox rows. Claims
are durable and completion checks the claim ID. A returned provider receipt records acceptance
by the provider. Ambiguous or abandoned deliveries are retained as unknown and receive no
automatic replay. Retry and account-level sending schedules survive application restart.

The [Telegram provider](../operations/telegram-setup.md) uses an independent asynchronous
receive operation while the communication engine continues delivering pending messages.
[ADR 0019](../adr/0019-telegram-polling-delivery.md) and
[ADR 0020](../adr/0020-local-telegram-pairing.md) cover cursor recovery and owner pairing.
