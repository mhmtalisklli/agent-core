from pydantic import JsonValue

from agentcore.contracts import Payload, WorkflowNode


def mapped_input(node: WorkflowNode, original: Payload, previous: Payload) -> Payload:
    sources = {"run": original, "previous": previous}
    if not node.mapping:
        return sources[node.source]
    payload: Payload = {}
    for field, reference in node.mapping.items():
        root, *path = reference.split(".")
        value: JsonValue = sources[root]
        for key in path:
            if not isinstance(value, dict) or key not in value:
                raise ValueError("Workflow input mapping references a missing field")
            value = value[key]
        payload[field] = value
    return payload
