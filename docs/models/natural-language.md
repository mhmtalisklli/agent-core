# Master Agent in Turkish

Use requests such as “Sistem ne durumda?”, “İlk üç ajanı göster”, “15, 20 ve 30
sayılarını topla.”, “Son görev tamamlandı mı?” and “Bunun raporunu gönder.”
Supported integer sums use a strict deterministic grammar and the same workflow
permissions as explicit commands. Workflow writes require verifiable arguments in
the original text. To start a
named workflow with JSON, use for example `deterministic akışını başlat {"values":[1,2]}`.
Votes, approval, rejection and cancellation use existing deterministic commands or buttons.
Model output cannot add capabilities or choose an owner.

The application validates typed intents before executing existing handlers. Statements
about execution and numerical results come from the database and use deterministic
rendering. Recent owned run references come from durable conversation/run links, with
an owned execution lookup when the bounded window has no link. On a model timeout,
invalid output, load failure or saturation, the bot returns Turkish command guidance.
Model calls run away from polling and delivery, and slash commands retain the original path.

Use `/models`, `/modelstatus`, `/quota`, `/cost`, or `/modelperformance` for
configured models, last inference health, quota and observed usage. An unknown provider
value stays unknown. Conversation encryption at the application level and retention
controls remain open. Chat data stays local.
