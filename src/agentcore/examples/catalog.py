from pathlib import Path
from typing import Annotated

from pydantic import Field, StrictInt

from agentcore.agents.registry import AgentRegistry, SchemaRegistry, typed_agent
from agentcore.contracts import AgentContext, Contract

BoundedInt = Annotated[StrictInt, Field(ge=-1_000_000, le=1_000_000)]


class ArithmeticInput(Contract):
    values: tuple[BoundedInt, ...] = Field(min_length=1, max_length=1000)


class ArithmeticOutput(Contract):
    total: StrictInt
    count: StrictInt


class ArithmeticCheck(ArithmeticInput):
    result: ArithmeticOutput


class DocumentInput(Contract):
    text: str = Field(min_length=1, max_length=4000)


class DocumentAnalysis(Contract):
    words: list[str]
    word_count: int


class DocumentReport(Contract):
    title: str
    tags: list[str]
    analysis: DocumentAnalysis


async def validate_input(context: AgentContext, data: ArithmeticInput) -> ArithmeticInput:
    return data


async def process(context: AgentContext, data: ArithmeticInput) -> ArithmeticOutput:
    context.require("compute:sum")
    return ArithmeticOutput(total=sum(data.values), count=len(data.values))


async def validate_result(context: AgentContext, data: ArithmeticCheck) -> ArithmeticOutput:
    if data.result.count != len(data.values) or data.result.total != sum(data.values):
        raise ValueError("Result failed validation")
    return data.result


async def normalize(context: AgentContext, data: DocumentInput) -> DocumentInput:
    return DocumentInput(text=" ".join(data.text.split()))


async def analyze(context: AgentContext, data: DocumentInput) -> DocumentAnalysis:
    words = data.text.lower().split()
    return DocumentAnalysis(words=words, word_count=len(words))


async def report(context: AgentContext, data: DocumentAnalysis) -> DocumentReport:
    return DocumentReport(title="Document analysis", tags=sorted(set(data.words)), analysis=data)


def load_agents(path: Path) -> AgentRegistry:
    schemas = SchemaRegistry(
        [
            ("arithmetic.input@1", ArithmeticInput),
            ("arithmetic.output@1", ArithmeticOutput),
            ("arithmetic.check@1", ArithmeticCheck),
            ("document.input@1", DocumentInput),
            ("document.analysis@1", DocumentAnalysis),
            ("document.report@1", DocumentReport),
        ]
    )
    return AgentRegistry.load(
        path,
        {
            ("input_validation", "1.0.0"): typed_agent(ArithmeticInput, validate_input),
            ("processing", "1.0.0"): typed_agent(ArithmeticInput, process),
            ("result_validation", "1.0.0"): typed_agent(ArithmeticCheck, validate_result),
            ("document_normalize", "1.0.0"): typed_agent(DocumentInput, normalize),
            ("document_analyze", "1.0.0"): typed_agent(DocumentInput, analyze),
            ("document_report", "1.0.0"): typed_agent(DocumentAnalysis, report),
        },
        schemas,
    )
