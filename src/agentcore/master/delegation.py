from uuid import UUID, uuid5

from pydantic import Field

from agentcore.contracts import Contract, StartRun, TaskPlan
from agentcore.services.runs import InvalidInput, NotFound, RunService


class DelegationRequest(Contract):
    tasks: tuple[StartRun, ...] = Field(min_length=1, max_length=3)


def prepare(
    runs: RunService, request: DelegationRequest, request_id: UUID, owner: UUID
) -> tuple[TaskPlan, ...]:
    plans = []
    for index, item in enumerate(request.tasks):
        try:
            workflow = runs.workflows.resolve(item.workflow_id, item.workflow_version)
            nodes = [
                runs.registry.resolve(node.agent or "", node.agent_version or "")
                for node in workflow.nodes
                if node.kind == "agent"
            ]
            outputs = tuple(
                dict.fromkeys(
                    runs.registry.resolve(node.agent or "", node.agent_version or "").output_schema
                    for node in workflow.nodes
                    if node.terminal and node.kind == "agent"
                )
            )
        except KeyError:
            raise NotFound("Workflow or dependency missing") from None
        if len(workflow.nodes) > 16 or not outputs:
            raise InvalidInput("Workflow exceeds delegation limits")
        plans.append(
            TaskPlan(
                task_id=uuid5(request_id, str(index)),
                request_id=request_id,
                owner_id=owner,
                objective=f"Run registered workflow {workflow.id}",
                workflow=workflow.id,
                version=workflow.version,
                input=item.input,
                dependencies=tuple(dict.fromkeys(f"{agent.id}@{agent.version}" for agent in nodes)),
                max_nodes=len(workflow.nodes),
                output_contracts=outputs,
                group_size=len(request.tasks),
            )
        )
    return tuple(plans)
