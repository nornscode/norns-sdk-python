"""Doors, grants and ask_agent results."""

import json

import httpx
import pytest
import respx

from norns import Agent, NornsClient
from norns.client import _render_message, definition_body

BASE_URL = "http://localhost:4000"


@pytest.fixture
def client():
    c = NornsClient(BASE_URL, api_key="nrn_test123")
    yield c
    c.close()


def test_doors_go_in_the_definition_only_when_given():
    agents = [Agent(name="sam", system_prompt="."), Agent(name="sam-family", system_prompt=".")]
    assert "doors" not in definition_body(agents)
    assert definition_body(agents, doors={"family": "sam-family"})["doors"] == [{"name": "family", "subagent": "sam-family"}]
    assert definition_body(agents, doors=[{"name": "family", "subagent": "sam-family"}])["doors"] == [
        {"name": "family", "subagent": "sam-family"}
    ]


@respx.mock
def test_define_sends_doors(client):
    route = respx.put(f"{BASE_URL}/api/v2/agents/sam").mock(
        return_value=httpx.Response(200, json={"data": {"version": 1, "changed": True}})
    )
    client.define("sam", [Agent(name="sam-family", system_prompt=".")], doors={"family": "sam-family"})
    assert json.loads(route.calls[0].request.content)["doors"] == [{"name": "family", "subagent": "sam-family"}]


@respx.mock
def test_grant_list_and_revoke(client):
    created = respx.post(f"{BASE_URL}/api/v2/agents/sam/grants").mock(
        return_value=httpx.Response(201, json={"data": {"id": 4, "door": "family"}})
    )
    respx.get(f"{BASE_URL}/api/v2/agents/sam/grants").mock(
        return_value=httpx.Response(200, json={"data": {"doors": [], "incoming": [{"id": 4}], "outgoing": []}})
    )
    revoked = respx.delete(f"{BASE_URL}/api/v2/agents/sam/grants/4").mock(return_value=httpx.Response(204))

    assert client.grant("sam", "family", "family", expires_at="2027-01-01T00:00:00Z")["id"] == 4
    assert json.loads(created.calls[0].request.content) == {"from": "family", "door": "family", "expires_at": "2027-01-01T00:00:00Z"}
    assert client.list_grants("sam")["incoming"] == [{"id": 4}]
    client.revoke_grant("sam", 4)
    assert revoked.called


def _ask(kind, data, content=""):
    return _render_message({"role": "tool", "kind": kind, "data": data, "content": content})["content"]


def test_render_ask_results():
    data = {"agent": "sam", "door": "family", "run_id": 9}
    assert json.loads(_ask("ask_answered", data, "March 3.")) == {
        "status": "answered", "agent": "sam", "door": "family", "run_id": 9, "answer": "March 3.",
    }
    assert json.loads(_ask("ask_declined", data))["status"] == "declined"
    assert json.loads(_ask("ask_timed_out", data))["status"] == "timed_out"
    assert json.loads(_ask("ask_failed", {"agent": "sam", "door": "family", "reason": "agent_paused"}))["error"] == "agent_paused"
    assert "not granted" in _ask("ask_no_grant", {"agent": "sam", "door": None})
    assert "family, work" in _ask("ask_door_required", {"agent": "sam", "door": None, "doors": ["family", "work"]})
