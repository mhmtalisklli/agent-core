from collections.abc import Callable
from typing import TypedDict

from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from agentcore.contracts import AgentOutput, RunStatus, WorkflowRun
from agentcore.services.execution import AgentExecutor, ExecutionFailed
from agentcore.services.runs import WORKFLOWS, RunService


class GraphState(TypedDict, total=False):
    approved: bool
    output: dict[str, int]
    done: bool


class WorkflowEngine:
    def __init__(self, service: RunService, saver: BaseCheckpointSaver[str]) -> None:
        self.service = service
        self.saver = saver
        self.executor = AgentExecutor(service)

    def _graph(
        self, run: WorkflowRun
    ) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
        workflow = WORKFLOWS[run.workflow_id]
        if workflow.version != run.workflow_version:
            raise ExecutionFailed("workflow_version_unavailable")
        builder = StateGraph(GraphState)

        def agent_node(agent_id: str) -> Callable[[GraphState], GraphState]:
            definition = next(item for item in run.agent_definitions if item.id == agent_id)

            def invoke(state: GraphState) -> GraphState:
                previous = (
                    AgentOutput.model_validate(state["output"]) if "output" in state else None
                )
                result = self.executor.execute(run, definition, previous)
                if isinstance(result.output, AgentOutput):
                    return {
                        "output": {"total": result.output.total, "count": result.output.count},
                        "done": agent_id == "result_validation",
                    }
                return {}

            return invoke

        def approval(_: GraphState) -> GraphState:
            return {"approved": interrupt({"step": "processing"}) is True}

        def route(state: GraphState) -> str:
            return "processing" if state["approved"] else END

        for agent_id in workflow.agent_ids:
            builder.add_node(agent_id, RunnableLambda(agent_node(agent_id)))
        builder.add_edge(START, "input_validation")
        if workflow.requires_approval:
            builder.add_node("approval", RunnableLambda(approval))
            builder.add_edge("input_validation", "approval")
            builder.add_conditional_edges("approval", route, ["processing", END])
        else:
            builder.add_edge("input_validation", "processing")
        builder.add_edge("processing", "result_validation")
        builder.add_edge("result_validation", END)
        return builder.compile(checkpointer=self.saver)

    def execute(self, run: WorkflowRun) -> tuple[RunStatus, AgentOutput | None]:
        graph = self._graph(run)
        config: RunnableConfig = {"configurable": {"thread_id": str(run.id)}}
        snapshot = graph.get_state(config)
        if snapshot.interrupts:
            approval = self.service.approval_for(run.id)
            if approval is None or approval.approved is None:
                return RunStatus.WAITING, None
            graph.invoke(Command(resume=approval.approved), config, durability="sync")
        elif snapshot.next:
            graph.invoke(None, config, durability="sync")
        elif not snapshot.values:
            graph.invoke({}, config, durability="sync")
        snapshot = graph.get_state(config)
        if snapshot.interrupts:
            return RunStatus.WAITING, None
        if snapshot.values.get("approved") is False:
            return RunStatus.REJECTED, None
        if snapshot.values.get("done"):
            return RunStatus.SUCCEEDED, AgentOutput.model_validate(snapshot.values["output"])
        raise ExecutionFailed("incomplete_checkpoint")
