from uuid import uuid4

import pytest

from agentcore.contracts import StartRun
from agentcore.master.delegation import DelegationRequest, prepare
from agentcore.services.runs import Conflict, InvalidInput, NotFound


def request(*values):
    return DelegationRequest(
        tasks=tuple(
            StartRun(
                workflow_id="deterministic", input={"values": item}, idempotency_key=str(uuid4())
            )
            for item in values
        )
    )


def test_delegation_is_atomic_owner_scoped_and_idempotent(service):
    parent, owner, correlation = uuid4(), uuid4(), uuid4()
    invalid = prepare(service, request([1], ["bad"]), parent, owner)
    with pytest.raises(InvalidInput):
        service.submit_plan(parent, owner, correlation, invalid)
    with pytest.raises(NotFound):
        service.owned_delegation(parent, owner)
    plans = prepare(service, request([1], [7, 3]), parent, owner)
    assert plans[0].task_id != plans[1].task_id
    children = service.submit_plan(parent, owner, correlation, plans)
    assert len(children) == 2
    assert all(item.correlation_id == correlation for item in children)
    assert service.submit_plan(parent, owner, correlation, plans) == children
    assert service.owned_delegation(parent, owner) == children
    with pytest.raises(NotFound):
        service.owned_delegation(parent, uuid4())
    with pytest.raises(Conflict):
        service.submit_plan(parent, owner, uuid4(), plans)
    ordinary_origin = uuid4()
    service.submit(request([4]).tasks[0], owner_id=owner, origin_ref=ordinary_origin)
    with pytest.raises(NotFound):
        service.owned_delegation(ordinary_origin, owner)
