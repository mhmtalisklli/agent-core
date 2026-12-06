import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from agentcore.contracts import AgentContext, Contract
from agentcore.observability.events import execution_event


@dataclass(frozen=True)
class Tool[Input: Contract, Output: Contract]:
    name: str
    permission: str
    effect: Literal["read_only", "state_changing"]
    input_type: type[Input]
    output_type: type[Output]
    handler: Callable[[AgentContext, Input], Awaitable[Output]]
    timeout: float = 1

    async def call(self, context: AgentContext, value: Input) -> Output:
        code: str | None = "interrupted"
        try:
            context.require(self.permission)
            if self.effect == "state_changing":
                context.require(f"{self.permission}:write")
            value = self.input_type.model_validate(value.model_dump(), strict=True)
            async with asyncio.timeout(self.timeout):
                output = await self.handler(context, value)
            checked = self.output_type.model_validate(output.model_dump(), strict=True)
            code = None
            return checked
        except PermissionError:
            code = "permission_denied"
            raise
        except TimeoutError:
            code = "timeout"
            raise
        except ValueError:
            code = "validation_error"
            raise
        except Exception:
            code = "tool_error"
            raise
        finally:
            execution_event(
                run_id=context.run_id,
                correlation_id=context.correlation_id,
                workflow_id=context.workflow_id,
                agent_id=self.name,
                execution_status="tool_failed" if code else "tool_succeeded",
                error_code=code,
            )


class ToolRegistry:
    def __init__(self) -> None:
        self._names: set[str] = set()

    def register[I: Contract, O: Contract](self, tool: Tool[I, O]) -> Tool[I, O]:
        if tool.name in self._names or not 0 < tool.timeout <= 10:
            raise ValueError("Duplicate tool or invalid timeout")
        self._names.add(tool.name)
        return tool
