from collections.abc import Callable
from time import monotonic
from typing import TypedDict

from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import TypeAdapter

from agentcore.contracts import Payload, RunStatus, WorkflowNode, WorkflowRun
from agentcore.services.execution import AgentExecutor, ExecutionFailed
from agentcore.services.runs import RunService
from agentcore.workflows.mapping import mapped_input

payload_adapter = TypeAdapter(Payload)


class GraphState(TypedDict, total=False):
    approved: bool
    output: Payload
    done: bool


class WorkflowEngine:
    def __init__(self, service: RunService, saver: BaseCheckpointSaver[str]) -> None:
        self.service = service
        self.saver = saver
        self.executor = AgentExecutor(service)

    def _graph(
        self,
        run: WorkflowRun,
        deadline: float | None,
    ) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
        workflow = run.workflow_definition
        if workflow is None or (workflow.id, workflow.version) != (
            run.workflow_id,
            run.workflow_version,
        ):
            raise ExecutionFailed("workflow_version_unavailable")
        definitions = {(item.id, item.version): item for item in run.agent_definitions}
        try:
            self.service.workflows.validate(workflow)
            for node in workflow.nodes:
                if node.kind == "agent":
                    self.service.registry.verify(
                        definitions[node.agent or "", node.agent_version or ""]
                    )
        except (KeyError, ValueError):
            raise ExecutionFailed("definition_version_unavailable") from None

        builder = StateGraph(GraphState)

        def agent_node(node: WorkflowNode) -> Callable[[GraphState], GraphState]:
            definition = definitions[node.agent or "", node.agent_version or ""]

            def invoke(state: GraphState) -> GraphState:
                try:
                    payload = mapped_input(node, run.input, state.get("output", {}))
                except ValueError:
                    raise ExecutionFailed("input_mapping_invalid") from None
                result = (
                    self.executor.execute(run, node.id, definition, payload)
                    if deadline is None
                    else self.executor.execute(run, node.id, definition, payload, deadline)
                )
                return {"output": result.output, "done": node.terminal}

            return invoke

        def approval(_: GraphState) -> GraphState:
            with self.service.transaction() as repo:
                self.service.assert_claim(repo, run)
            return {"approved": interrupt({"kind": "approval"}) is True}

        def route(node: WorkflowNode) -> Callable[[GraphState], str]:
            def choose(state: GraphState) -> str:
                if node.kind == "approval":
                    return (node.next or END) if state["approved"] else END
                router = self.service.workflows.routers[node.router or ""]
                target = node.routes.get(router(state["output"]))
                if target is None:
                    raise ExecutionFailed("route_not_configured")
                return target

            return choose

        for node in workflow.nodes:
            builder.add_node(
                node.id,
                RunnableLambda(approval if node.kind == "approval" else agent_node(node)),
            )
        builder.add_edge(START, workflow.entrypoint)
        for node in workflow.nodes:
            if node.kind == "approval":
                builder.add_conditional_edges(node.id, route(node), [node.next or END, END])
            elif node.router:
                builder.add_conditional_edges(node.id, route(node), list(set(node.routes.values())))
            else:
                builder.add_edge(node.id, node.next or END)
        return builder.compile(checkpointer=self.saver)

    def execute(
        self, run: WorkflowRun, seconds: int | None = None
    ) -> tuple[RunStatus, Payload | None]:
        deadline = monotonic() + seconds if seconds is not None else None
        graph = self._graph(run, deadline)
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
            return RunStatus.SUCCEEDED, payload_adapter.validate_python(snapshot.values["output"])
        raise ExecutionFailed("incomplete_checkpoint")
