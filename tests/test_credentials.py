"""Credentials: stand-ins on tool tasks, and the gateway address."""

import asyncio
import json

import httpx
import respx

import pytest

from norns import Agent, Norns, credential, gateway_url, tool
from norns.client import agent_body


def _worker():
    return Norns("https://norns.example.com/", api_key="nrn_test")


def test_credentials_go_in_model_config():
    body = agent_body(Agent(name="coder", credentials=["github", "stripe"]))
    assert body["model_config"]["tools"] == {"credentials": ["github", "stripe"]}

    assert "tools" not in agent_body(Agent(name="plain"))["model_config"]


def test_a_tool_reads_its_stand_in_and_the_gateway_address():
    seen = []

    @tool
    def open_issue() -> str:
        """Open an issue."""
        seen.append(
            (
                credential("github"),
                credential("missing"),
                gateway_url("api.github.com"),
                gateway_url("API.github.com", "/repos/a/b"),
            )
        )
        return "ok"

    task = {
        "tool_name": "open_issue",
        "input": {},
        "run_id": 7,
        "credentials": {"github": "nst_abc"},
    }
    result = asyncio.run(_worker()._handle_tool_task(task, {"open_issue": open_issue}))

    assert result["status"] == "ok"
    assert seen == [
        (
            "nst_abc",
            None,
            "https://norns.example.com/gateway/api.github.com",
            "https://norns.example.com/gateway/api.github.com/repos/a/b",
        )
    ]
    assert credential("github") is None


def test_async_tools_see_them_too():
    seen = []

    @tool
    async def charge() -> str:
        """Charge."""
        seen.append(credential("stripe"))
        return "ok"

    task = {"tool_name": "charge", "input": {}, "credentials": {"stripe": "nst_s"}}
    asyncio.run(_worker()._handle_tool_task(task, {"charge": charge}))
    assert seen == ["nst_s"]


def test_a_task_from_an_older_server_has_no_credentials():
    seen = []

    @tool
    def t() -> str:
        """T."""
        seen.append(credential("github"))
        return "ok"

    asyncio.run(_worker()._handle_tool_task({"tool_name": "t", "input": {}}, {"t": t}))
    assert seen == [None]


def test_gateway_url_outside_a_tool_call_or_with_a_url():
    with pytest.raises(RuntimeError):
        gateway_url("api.github.com")

    @tool
    def bad() -> str:
        """Bad."""
        gateway_url("https://api.github.com")
        return "ok"

    result = asyncio.run(
        _worker()._handle_tool_task({"tool_name": "bad", "input": {}}, {"bad": bad})
    )
    assert result["status"] == "error"


@respx.mock
def test_client_stand_ins_outside_a_run():
    from norns import NornsClient

    route = respx.post("http://norns.test/api/v2/credentials/stand-ins").mock(
        return_value=httpx.Response(200, json={"data": {"person": "owner", "stand_ins": {"google": "nst_x"},
                                                        "expires_in": 300}}))
    client = NornsClient("http://norns.test", api_key="k")
    data = client.stand_ins("pls", ["google"])
    assert data["stand_ins"] == {"google": "nst_x"}
    assert json.loads(route.calls[0].request.content) == {"agent": "pls", "credentials": ["google"]}
    assert client.gateway_url("gmail.googleapis.com", "/gmail/v1") == "http://norns.test/gateway/gmail.googleapis.com/gmail/v1"
