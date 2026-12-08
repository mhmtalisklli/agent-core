import asyncio
from typing import cast
from uuid import uuid4

from agentcore.communication.contracts import Capability
from agentcore.master.dialogue import Dialogue, ReadTool
from agentcore.providers.base import DataClass
from agentcore.providers.router import ModelRouter


def test_multiple_reads_share_one_private_planning_request():
    class SyntheticRouter:
        def __init__(self):
            self.requests = []
            self.responses = iter(
                [
                    {
                        "calls": [
                            {"tool": "health"},
                            {"tool": "pending"},
                            {"tool": "unregistered"},
                        ],
                        "answer": "Veritabanı kapalı, iş beklemiyor.",
                    },
                    {
                        "answer": "Veritabanı erişilebilir, 2 iş bekliyor.",
                        "sources": ["health", "pending"],
                    },
                ]
            )

        async def interpret(self, owner, request, validate, **kwargs):
            self.requests.append(request)
            return validate(next(self.responses))

    router = SyntheticRouter()
    dialogue = Dialogue(cast(ModelRouter, router))
    result = asyncio.run(
        dialogue.run(
            "Veritabanı ve işler nasıl?",
            uuid4(),
            uuid4(),
            (),
            {
                "health": ReadTool(
                    "Health", Capability.STATUS, lambda _: "Veritabanı erişilebilir."
                ),
                "pending": ReadTool("Pending", Capability.RUNS, lambda _: "2 iş bekliyor."),
            },
            lambda _: True,
        )
    )
    assert result is not None
    assert result.calls == ("health", "pending")
    assert result.scopes == {Capability.STATUS, Capability.RUNS}
    assert all(item.data_class == DataClass.PRIVATE for item in router.requests)
    assert len(router.requests) == 1
    assert result.text == "Veritabanı erişilebilir.\n\n2 iş bekliyor."


def test_revoked_tool_is_never_called():
    class SyntheticRouter:
        async def interpret(self, owner, request, validate, **kwargs):
            return validate({"calls": [{"tool": "health"}]})

    calls = []
    decisions = iter([True, False])
    result = asyncio.run(
        Dialogue(cast(ModelRouter, SyntheticRouter())).run(
            "Durum?",
            uuid4(),
            uuid4(),
            (),
            {
                "health": ReadTool(
                    "Health", Capability.STATUS, lambda _: calls.append("called") or "OK"
                )
            },
            lambda _: next(decisions),
        )
    )
    assert result is None and not calls


def test_rejects_new_numbers_and_action_claims():
    evidence = {"pending": "4 iş bekliyor."}
    assert not Dialogue._grounded("9 iş bekliyor.", ("pending",), evidence, "")
    assert not Dialogue._grounded("Takibi kaydettim.", ("pending",), evidence, "")


def test_audited_match_facts_are_not_rephrased_by_the_model():
    class SyntheticRouter:
        async def interpret(self, owner, request, validate, **kwargs):
            return validate(
                {
                    "calls": [{"tool": "match_research"}],
                    "answer": "Bu akşam için tahmin yapılmadı.",
                }
            )

    facts = "5 maçın maç öncesi olasılık hesabı kayıtlı."
    result = asyncio.run(
        Dialogue(cast(ModelRouter, SyntheticRouter())).run(
            "Bu akşama bakmış mıydık?",
            uuid4(),
            uuid4(),
            (),
            {
                "match_research": ReadTool(
                    "Kayıtlar", Capability.RUNS, lambda _: facts, authoritative=True
                )
            },
            lambda _: True,
        )
    )
    assert result is not None and result.text == facts


def test_cloud_uses_only_closed_project_words_and_no_history():
    from datetime import UTC, datetime

    from agentcore.communication.contracts import HistoryMessage, MessageContent
    from agentcore.master.cloud_scope import public_project_question

    class SyntheticRouter:
        def __init__(self):
            self.requests = []

        async def interpret(self, owner, request, validate, **kwargs):
            self.requests.append((request, kwargs.get("agent")))
            return validate({"calls": [{"tool": "match_research"}]})

    router = SyntheticRouter()
    dialogue = Dialogue(cast(ModelRouter, router), True)
    history = [
        HistoryMessage(
            id=1,
            direction="inbound",
            correlation_id=uuid4(),
            created_at=datetime.now(UTC),
            content=MessageContent(text="unshared history"),
        )
    ]
    result = asyncio.run(
        dialogue.run(
            "Bugün maç analizi ne durumda?",
            uuid4(),
            uuid4(),
            history,
            {"match_research": ReadTool("Maç araştırması", Capability.RUNS, lambda _: "5 kayıt")},
            lambda _: True,
        )
    )
    assert result is not None and result.text == "5 kayıt"
    [(request, agent)] = router.requests
    assert request.data_class is DataClass.PUBLIC and agent == "football_analysis"
    assert not request.explicit_model and not request.native_read_plan
    assert "unshared history" not in request.messages[1].content
    assert public_project_question("Bugün maç analizi Ali") == "bugün maç analizi"
    assert not public_project_question("Bugün maç analizi parola")
    assert not public_project_question("Bugün maç analizi 12345")
    assert not public_project_question("Bugün maç analizi http://server.local")
