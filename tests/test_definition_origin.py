"""Realm definitions and run origin."""

import asyncio
import json

import httpx
import pytest
import respx

from norns import Agent, Norns, NornsClient, current_run_id, tool

BASE_URL = "http://localhost:4000"


@pytest.fixture
def client():
    c = NornsClient(BASE_URL, api_key="nrn_test123")
    yield c
    c.close()


def _answer(**data):
    return httpx.Response(200, json={"data": {"version": 1, "changed": True, "diff": {}, "summary": "", "kept": [], "agents": [], **data}})


@respx.mock
def test_define_pushes_the_whole_realm(client):
    route = respx.put(f"{BASE_URL}/api/v2/agents/fulla").mock(return_value=_answer(version=3))
    agents = [
        Agent(name="fulla", system_prompt="You are Fulla.", subagents={"mode": "allowlist", "allowed_agents": ["fulla-reminder"]}),
        Agent(name="fulla-group-1", system_prompt="Group.", family="fulla-group"),
    ]

    data = client.define("fulla", agents, channels={"signal": ["fulla", "fulla-group-1"]}, name="Fulla")

    assert data["version"] == 3
    body = json.loads(route.calls[0].request.content)
    assert body["name"] == "Fulla"
    assert body["channels"] == [{"name": "signal", "to": ["fulla", "fulla-group-1"]}]
    assert [s["name"] for s in body["subagents"]] == ["fulla", "fulla-group-1"]
    assert body["subagents"][0]["model_config"]["subagents"]["allowed_agents"] == ["fulla-reminder"]
    assert "family" not in body["subagents"][0]
    assert body["subagents"][1]["family"] == "fulla-group"


@respx.mock
def test_send_message_records_source_and_origin(client):
    route = respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 9, "status": "accepted"})
    )
    client.send_message(1, "hi", source="signal", origin_run_id=4)
    body = json.loads(route.calls[0].request.content)
    assert body["source"] == "signal"
    assert body["origin_run_id"] == 4


@respx.mock
def test_send_message_outside_a_tool_sends_no_origin(client):
    route = respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 9, "status": "accepted"})
    )
    assert current_run_id() is None
    client.send_message(1, "hi")
    assert "origin_run_id" not in json.loads(route.calls[0].request.content)


def _worker():
    return Norns(BASE_URL, api_key="nrn_test123")


@pytest.mark.parametrize("asynchronous", [False, True])
@respx.mock
def test_a_tool_that_sends_a_message_records_its_run(asynchronous):
    route = respx.post(f"{BASE_URL}/api/v2/subagents/7/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 99, "status": "accepted"})
    )
    seen = []

    def body():
        seen.append(current_run_id())
        with NornsClient(BASE_URL, api_key="nrn_test123") as c:
            c.send_message(7, "remind me")
        return "ok"

    if asynchronous:
        @tool
        async def remind() -> str:
            """Remind."""
            return body()
    else:
        @tool
        def remind() -> str:
            """Remind."""
            return body()

    result = asyncio.run(_worker()._handle_tool_task({"tool_name": "remind", "input": {}, "run_id": 41}, {"remind": remind}))

    assert result["status"] == "ok"
    assert seen == [41]
    assert json.loads(route.calls[0].request.content)["origin_run_id"] == 41
    assert current_run_id() is None


@respx.mock
def test_an_implied_origin_in_another_realm_is_dropped(client):
    route = respx.post(f"{BASE_URL}/api/v2/subagents/7/messages").mock(side_effect=[
        httpx.Response(422, json={"error": {"origin_run_id": ["is not a run of this agent's realm"]}}),
        httpx.Response(202, json={"run_id": 99, "status": "accepted"}),
    ])

    @tool
    def remind() -> str:
        """Remind."""
        return str(client.send_message(7, "remind me").run_id)

    result = asyncio.run(_worker()._handle_tool_task({"tool_name": "remind", "input": {}, "run_id": 41}, {"remind": remind}))

    assert result == {"status": "ok", "result": "99"}
    assert "origin_run_id" in json.loads(route.calls[0].request.content)
    assert "origin_run_id" not in json.loads(route.calls[1].request.content)


@respx.mock
def test_an_explicit_origin_that_is_refused_raises(client):
    respx.post(f"{BASE_URL}/api/v2/subagents/7/messages").mock(
        return_value=httpx.Response(422, json={"error": {"origin_run_id": ["is not a run of this agent's realm"]}})
    )
    with pytest.raises(httpx.HTTPStatusError):
        client.send_message(7, "x", origin_run_id=5)


@respx.mock
def test_run_with_realm_pushes_a_definition_instead_of_each_agent(monkeypatch):
    put = respx.put(f"{BASE_URL}/api/v2/agents/fulla").mock(return_value=_answer(version=2, kept=["fulla-watch"]))
    listing = respx.get(f"{BASE_URL}/api/v2/subagents").mock(return_value=httpx.Response(200, json={"data": []}))
    worker = _worker()

    async def no_loop(agents, wid):
        return None

    monkeypatch.setattr(worker, "_run_loop", no_loop)
    worker.run([Agent(name="fulla", system_prompt="x")], realm="fulla", channels={"signal": ["fulla"]})

    assert put.called
    assert not listing.called
    assert json.loads(put.calls[0].request.content)["channels"] == [{"name": "signal", "to": ["fulla"]}]


def test_role_and_purpose_are_sent_only_when_set():
    from norns.client import definition_body

    body = definition_body([
        Agent(name="pls", system_prompt="Manager."),
        Agent(name="pls-reminder", system_prompt="Reminds.", role="subagent", purpose="Carries one reminder."),
    ])
    assert "role" not in body["subagents"][0] and "purpose" not in body["subagents"][0]
    assert body["subagents"][1]["role"] == "subagent"
    assert body["subagents"][1]["purpose"] == "Carries one reminder."


def test_an_unknown_role_is_refused():
    import pytest

    with pytest.raises(ValueError, match="role"):
        Agent(name="x", system_prompt="X.", role="helper")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_tool_sees_who_its_run_acts_for(asynchronous):
    from norns import acting_for, current_caller

    seen = []

    def body():
        seen.append((current_caller(), acting_for()))
        return "ok"

    if asynchronous:
        @tool
        async def whoami() -> str:
            """Who."""
            return body()
    else:
        @tool
        def whoami() -> str:
            """Who."""
            return body()

    dana = {"kind": "person", "id": "slack-acme:U2", "shared": True}
    launched = {"kind": "agent", "id": "subagent:3", "for": dana}
    task = {"tool_name": "whoami", "input": {}, "run_id": 41, "caller": launched}
    asyncio.run(_worker()._handle_tool_task(task, {"whoami": whoami}))

    assert seen == [(launched, dana)]
    assert current_caller() is None


def test_caller_rules_go_in_model_config_beside_the_allowlist():
    from norns.client import agent_body

    @tool
    def gmail_send() -> str:
        """Send."""
        return "ok"

    rules = [{"tools": ["gmail_*"], "callers": ["owner", "trigger"], "shared": False}]
    body = agent_body(Agent(name="pls", tools=[gmail_send], owners=["person:slack-acme:U1"], caller_rules=rules))
    assert body["model_config"]["tools"] == {"owners": ["person:slack-acme:U1"], "caller_rules": rules}

    body = agent_body(Agent(name="pls", tools=[gmail_send], allowed_tools=["gmail_send"], caller_rules=rules))
    assert body["model_config"]["tools"]["mode"] == "allowlist"
    assert body["model_config"]["tools"]["caller_rules"] == rules


def test_a_tool_declares_credentials_and_reads_the_callers_token():
    from norns import credential, credentials

    seen = []

    @tool(credentials=["google"])
    def search_my_mail(query: str) -> str:
        """Search the caller's mail."""
        seen.append((credential("google"), credential("github"), credentials()))
        return "ok"

    assert search_my_mail.to_registration()["credentials"] == ["google"]

    google = {"access_token": "ya29.x", "identity": "dana@example.com"}
    task = {"tool_name": "search_my_mail", "input": {"query": "q"}, "run_id": 7, "credentials": {"google": google}}
    asyncio.run(_worker()._handle_tool_task(task, {"search_my_mail": search_my_mail}))

    assert seen == [("ya29.x", None, {"google": google})]
    assert credential("google") is None
