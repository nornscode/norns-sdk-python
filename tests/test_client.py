"""Tests for NornsClient."""

import json

import httpx
import pytest
import respx

from norns import NornsClient
from norns.models import AgentResponse, ConversationResponse, EventResponse, RunResponse


BASE_URL = "http://localhost:4000"


@pytest.fixture
def client():
    c = NornsClient(BASE_URL, api_key="nrn_test123")
    yield c
    c.close()


# --- Auth ---


@respx.mock
def test_auth_header(client):
    route = respx.get(f"{BASE_URL}/api/v2/subagents").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    client.list_agents()
    assert route.calls[0].request.headers["authorization"] == "Bearer nrn_test123"


# --- Agents ---


@respx.mock
def test_list_agents(client):
    respx.get(f"{BASE_URL}/api/v2/subagents").mock(
        return_value=httpx.Response(200, json={"data": [
            {"id": 1, "name": "bot-1", "status": "active", "model": "claude-sonnet-5",
             "mode": "task", "system_prompt": "You help.", "max_steps": 50},
            {"id": 2, "name": "bot-2", "status": "active", "model": "claude-sonnet-5",
             "mode": "conversation", "system_prompt": "", "max_steps": 100},
        ]})
    )
    agents = client.list_agents()
    assert len(agents) == 2
    assert isinstance(agents[0], AgentResponse)
    assert agents[0].name == "bot-1"
    assert agents[1].mode == "conversation"


@respx.mock
def test_get_agent_by_id(client):
    respx.get(f"{BASE_URL}/api/v2/subagents/1").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 1, "name": "bot-1", "status": "active", "model": "claude-sonnet-5",
            "mode": "task", "system_prompt": "You help.", "max_steps": 50,
        }})
    )
    agent = client.get_agent(1)
    assert agent.id == 1
    assert agent.name == "bot-1"


@respx.mock
def test_get_agent_by_name(client):
    respx.get(f"{BASE_URL}/api/v2/subagents").mock(
        return_value=httpx.Response(200, json={"data": [
            {"id": 1, "name": "bot-1", "status": "active", "model": "claude-sonnet-5",
             "mode": "task", "system_prompt": "", "max_steps": 50},
            {"id": 2, "name": "support-bot", "status": "active", "model": "claude-sonnet-5",
             "mode": "conversation", "system_prompt": "", "max_steps": 50},
        ]})
    )
    agent = client.get_agent("support-bot")
    assert agent.id == 2


@respx.mock
def test_get_agent_by_name_not_found(client):
    respx.get(f"{BASE_URL}/api/v2/subagents").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    with pytest.raises(ValueError, match="Agent not found"):
        client.get_agent("nonexistent")


# --- Send Message ---


@respx.mock
def test_send_message_fire_and_forget(client):
    respx.get(f"{BASE_URL}/api/v2/subagents").mock(
        return_value=httpx.Response(200, json={"data": [
            {"id": 1, "name": "bot", "status": "active", "model": "m", "mode": "task",
             "system_prompt": "", "max_steps": 50},
        ]})
    )
    route = respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 42, "status": "accepted"})
    )

    result = client.send_message("bot", "Hello!")
    assert result.run_id == 42
    assert result.status == "accepted"
    assert result.output is None

    body = route.calls[0].request.read()
    import json
    parsed = json.loads(body)
    assert parsed["content"] == "Hello!"


@respx.mock
def test_send_message_with_conversation_key(client):
    respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 43, "status": "accepted"})
    )
    result = client.send_message(1, "Hi", conversation_key="slack:U01")
    assert result.conversation_key == "slack:U01"


@respx.mock
def test_send_message_wait(client):
    respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 42, "status": "accepted"})
    )
    respx.get(f"{BASE_URL}/api/v2/runs/42").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 42, "status": "completed", "output": "Here's your answer",
            "subagent_id": 1, "conversation_id": 1, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }})
    )

    result = client.send_message(1, "Hello!", wait=True, timeout=5)
    assert result.status == "completed"
    assert result.output == "Here's your answer"


@respx.mock
def test_send_message_wait_timeout(client):
    respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 42, "status": "accepted"})
    )
    respx.get(f"{BASE_URL}/api/v2/runs/42").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 42, "status": "running", "output": None,
            "subagent_id": 1, "conversation_id": 1, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }})
    )

    with pytest.raises(TimeoutError):
        client.send_message(1, "Hello!", wait=True, timeout=0.1)


# --- Run Inspection ---


@respx.mock
def test_get_run(client):
    respx.get(f"{BASE_URL}/api/v2/runs/42").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 42, "status": "completed", "output": "Done",
            "subagent_id": 1, "conversation_id": 5, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }})
    )
    run = client.get_run(42)
    assert isinstance(run, RunResponse)
    assert run.run_id == 42
    assert run.status == "completed"
    assert run.output == "Done"


@respx.mock
def test_get_run_parses_waiting_for(client):
    respx.get(f"{BASE_URL}/api/v2/runs/43").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 43, "status": "waiting", "output": None,
            "subagent_id": 1, "conversation_id": 5, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
            "waiting_for": {
                "question": "Book the 7pm show?",
                "tool_call_id": "call_ask",
                "asked_at": "2025-01-01T00:00:00Z",
            },
        }})
    )
    run = client.get_run(43)
    assert run.is_waiting
    assert run.waiting_for.question == "Book the 7pm show?"
    assert run.waiting_for.tool_call_id == "call_ask"


@respx.mock
def test_get_run_without_waiting_for(client):
    respx.get(f"{BASE_URL}/api/v2/runs/44").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 44, "status": "running", "output": None,
            "subagent_id": 1, "conversation_id": None, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }})
    )
    run = client.get_run(44)
    assert run.waiting_for is None
    assert not run.is_waiting


@respx.mock
def test_send_message_wait_stops_on_waiting(client):
    """A parked agent is waiting on the caller — don't poll until timeout."""
    respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 45, "status": "accepted"})
    )
    respx.get(f"{BASE_URL}/api/v2/runs/45").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 45, "status": "waiting", "output": None,
            "subagent_id": 1, "conversation_id": None, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
            "waiting_for": {"question": "7pm or 8pm?", "tool_call_id": "call_ask"},
        }})
    )

    result = client.send_message(1, "Book me a table", wait=True, timeout=5)
    assert result.is_waiting
    assert result.status == "waiting"
    assert result.waiting_for.question == "7pm or 8pm?"


_RUN_JSON = {"id": 50, "status": "cancelled", "output": None, "subagent_id": 1, "inserted_at": "2026-01-01T00:00:00Z"}


@respx.mock
def test_retry_run(client):
    route = respx.post(f"{BASE_URL}/api/v2/runs/45/retry").mock(
        return_value=httpx.Response(202, json={"status": "accepted", "run_id": 99})
    )
    assert client.retry_run(45) == 99
    assert route.calls[0].request.content == b""


@respx.mock
def test_retry_run_conflict_raises(client):
    respx.post(f"{BASE_URL}/api/v2/runs/45/retry").mock(return_value=httpx.Response(409, json={}))
    with pytest.raises(httpx.HTTPStatusError):
        client.retry_run(45)


@respx.mock
def test_cancel_run(client):
    route = respx.post(f"{BASE_URL}/api/v2/runs/50/cancel").mock(
        return_value=httpx.Response(200, json={"status": "cancelled", "run_id": 50, "data": _RUN_JSON})
    )
    run = client.cancel_run(50)
    assert run.run_id == 50
    assert run.status == "cancelled"
    assert route.calls[0].request.content == b""


@respx.mock
def test_run_summary(client):
    route = respx.get(f"{BASE_URL}/api/v2/runs/45/summary").mock(
        return_value=httpx.Response(200, json={"data": {"steps": 3, "tools": ["echo"]}})
    )
    assert client.run_summary(45) == {"steps": 3, "tools": ["echo"]}
    assert route.called


@respx.mock
def test_fork_run(client):
    route = respx.post(f"{BASE_URL}/api/v2/runs/45/fork").mock(
        return_value=httpx.Response(201, json={
            "status": "accepted", "run_id": 50, "subagent_id": 7, "data": {**_RUN_JSON, "status": "pending", "subagent_id": 7},
        })
    )
    fork = client.fork_run(45, 2, message="again", system_prompt="Be brief", model="claude-x")
    assert json.loads(route.calls[0].request.content) == {
        "step": 2, "message": "again", "system_prompt": "Be brief", "model": "claude-x",
    }
    assert fork.run_id == 50
    assert fork.agent_id == 7
    assert fork.run.run_id == 50
    assert fork.run.status == "pending"


@respx.mock
def test_fork_run_omits_unset_options(client):
    route = respx.post(f"{BASE_URL}/api/v2/runs/45/fork").mock(
        return_value=httpx.Response(201, json={"status": "accepted", "run_id": 50, "subagent_id": 1, "data": _RUN_JSON})
    )
    client.fork_run(45, 0)
    assert json.loads(route.calls[0].request.content) == {"step": 0}


@respx.mock
def test_reply(client):
    route = respx.post(f"{BASE_URL}/api/v2/runs/45/reply").mock(
        return_value=httpx.Response(202, json={"status": "accepted", "run_id": 45})
    )
    client.reply(45, "7pm")
    assert route.called
    assert json.loads(route.calls[0].request.content) == {"answer": "7pm"}


@respx.mock
def test_record_outcome(client):
    route = respx.post(f"{BASE_URL}/api/v2/runs/45/outcomes").mock(
        return_value=httpx.Response(201, json={"data": {"label": "performed", "score": 4.5}})
    )
    assert client.record_outcome(45, "performed", score=4.5, key="post-1")["label"] == "performed"
    assert json.loads(route.calls[0].request.content) == {"label": "performed", "score": 4.5, "key": "post-1"}


@respx.mock
def test_goals(client):
    created = respx.post(f"{BASE_URL}/api/v2/agents/goodhype/goals").mock(
        return_value=httpx.Response(201, json={"data": {"id": 9, "status": "active"}})
    )
    goal = client.create_goal("goodhype", "growth-daily", "Reach 1,000", "1,000 followers", budget_usd=150,
                              metric={"name": "followers", "target": 1000})
    assert goal["id"] == 9
    assert json.loads(created.calls[0].request.content) == {
        "subagent": "growth-daily", "title": "Reach 1,000", "target": "1,000 followers",
        "budget_usd": 150, "metric": {"name": "followers", "target": 1000},
    }

    listed = respx.get(f"{BASE_URL}/api/v2/agents/goodhype/goals").mock(return_value=httpx.Response(200, json={"data": []}))
    assert client.list_goals("goodhype", status="active") == []
    assert listed.calls[0].request.url.params["status"] == "active"

    patched = respx.patch(f"{BASE_URL}/api/v2/agents/goodhype/goals/9").mock(
        return_value=httpx.Response(200, json={"data": {"id": 9, "status": "paused"}})
    )
    assert client.update_goal("goodhype", 9, status="paused")["status"] == "paused"
    assert json.loads(patched.calls[0].request.content) == {"status": "paused"}

    respx.get(f"{BASE_URL}/api/v2/agents/goodhype/goals/9/entries").mock(
        return_value=httpx.Response(200, json={"data": [{"kind": "note"}]})
    )
    assert client.goal_entries("goodhype", 9, kind="note") == [{"kind": "note"}]

    client.create_goal("goodhype", "growth-daily", "T", "t", checker="growth-checker", review_cron="0 9 * * 1",
                       public=True, public_tools=["x_post"], fresh_runs=False)
    body = json.loads(created.calls[1].request.content)
    assert body["checker"] == "growth-checker" and body["public"] is True
    assert body["public_tools"] == ["x_post"] and body["fresh_runs"] is False and body["review_cron"] == "0 9 * * 1"

    decided = respx.post(f"{BASE_URL}/api/v2/agents/goodhype/goals/9/milestones/4/decide").mock(
        return_value=httpx.Response(200, json={"data": {"id": 9}})
    )
    client.decide_milestone("goodhype", 9, 4, False, note="Show the numbers")
    assert json.loads(decided.calls[0].request.content) == {"approve": False, "note": "Show the numbers"}


@respx.mock
def test_list_runs_by_outcome_and_run_fields(client):
    route = respx.get(f"{BASE_URL}/api/v2/runs").mock(
        return_value=httpx.Response(200, json={"data": [
            {"id": 7, "status": "completed", "subagent_id": 1, "inserted_at": "2025-01-01T00:00:00Z",
             "caller": {"kind": "api", "id": "pls-web"}, "outcomes": [{"label": "good"}]},
        ]})
    )
    runs = client.list_runs(outcome="good")
    assert route.calls[0].request.url.params["outcome"] == "good"
    assert runs[0].caller == {"kind": "api", "id": "pls-web"}
    assert runs[0].outcomes == [{"label": "good"}]


@respx.mock
def test_pause_resume_spend(client):
    agent = {"id": 3, "slug": "pls", "paused": True}
    pause = respx.post(f"{BASE_URL}/api/v2/agents/pls/pause").mock(return_value=httpx.Response(200, json={"data": agent}))
    resume = respx.post(f"{BASE_URL}/api/v2/agents/pls/resume").mock(
        return_value=httpx.Response(200, json={"data": {**agent, "paused": False}})
    )
    respx.get(f"{BASE_URL}/api/v2/agents/pls/spend").mock(
        return_value=httpx.Response(200, json={"data": {"hourly": {"spent_usd": "0.12"}, "paused": False}})
    )
    assert client.pause("pls")["paused"] is True
    assert client.resume("pls")["paused"] is False
    assert client.spend("pls")["hourly"]["spent_usd"] == "0.12"
    assert pause.called and resume.called


@respx.mock
def test_set_spend_caps_sends_only_what_was_given(client):
    route = respx.patch(f"{BASE_URL}/api/v2/agents/pls").mock(
        return_value=httpx.Response(200, json={"data": {"slug": "pls"}})
    )
    client.set_spend_caps("pls", daily_usd=20, hourly_usd=None)
    assert json.loads(route.calls[0].request.content) == {"spend_caps": {"hourly_usd": None, "daily_usd": "20"}}


@respx.mock
def test_get_events(client):
    respx.get(f"{BASE_URL}/api/v2/runs/42/events").mock(
        return_value=httpx.Response(200, json={"data": [
            {"id": 1, "sequence": 1, "event_type": "llm_response",
             "payload": {"step": 1}, "source": "worker", "inserted_at": "2025-01-01T00:00:00Z"},
            {"id": 2, "sequence": 2, "event_type": "tool_call",
             "payload": {"name": "search"}, "source": "worker", "inserted_at": "2025-01-01T00:00:01Z"},
        ]})
    )
    events = client.get_events(42)
    assert len(events) == 2
    assert isinstance(events[0], EventResponse)
    assert events[0].event_type == "llm_response"
    assert events[1].payload == {"name": "search"}


# --- Conversations ---


@respx.mock
def test_list_conversations(client):
    respx.get(f"{BASE_URL}/api/v2/subagents/1/conversations").mock(
        return_value=httpx.Response(200, json={"data": [
            {"id": 10, "subagent_id": 1, "key": "slack:U01", "message_count": 5, "token_estimate": 1200},
        ]})
    )
    convos = client.list_conversations(1)
    assert len(convos) == 1
    assert isinstance(convos[0], ConversationResponse)
    assert convos[0].key == "slack:U01"


@respx.mock
def test_get_conversation(client):
    respx.get(f"{BASE_URL}/api/v2/subagents/1/conversations/slack:U01").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 10, "subagent_id": 1, "key": "slack:U01", "message_count": 5, "token_estimate": 1200,
        }})
    )
    convo = client.get_conversation(1, "slack:U01")
    assert convo.key == "slack:U01"
    assert convo.message_count == 5


@respx.mock
def test_delete_conversation(client):
    route = respx.delete(f"{BASE_URL}/api/v2/subagents/1/conversations/slack:U01").mock(
        return_value=httpx.Response(204)
    )
    client.delete_conversation(1, "slack:U01")
    assert route.called


# --- Agents API ---

AGENT = {"id": 3, "name": "Pls", "slug": "pls"}


@respx.mock
def test_list_agent_records(client):
    route = respx.get(f"{BASE_URL}/api/v2/agents").mock(
        return_value=httpx.Response(200, json={"data": [AGENT]})
    )
    assert client.list_agent_records() == [AGENT]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_list_agent_records_archived(client):
    route = respx.get(f"{BASE_URL}/api/v2/agents", params={"archived": "true"}).mock(
        return_value=httpx.Response(200, json={"data": [AGENT]})
    )
    assert client.list_agent_records(archived=True) == [AGENT]
    assert route.called


@respx.mock
def test_create_agent_sends_only_what_is_given(client):
    route = respx.post(f"{BASE_URL}/api/v2/agents").mock(
        return_value=httpx.Response(201, json={"data": AGENT})
    )
    assert client.create_agent(name="Pls", workers="shared") == AGENT
    assert json.loads(route.calls.last.request.content) == {"name": "Pls", "workers": "shared"}


@respx.mock
def test_create_agent_all_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/agents").mock(
        return_value=httpx.Response(201, json={"data": AGENT})
    )
    client.create_agent(name="Pls", slug="pls", workers="own", definition_owner="sdk")
    assert json.loads(route.calls.last.request.content) == {
        "name": "Pls", "slug": "pls", "workers": "own", "definition_owner": "sdk",
    }


@respx.mock
def test_get_agent_record(client):
    agent = {**AGENT, "subagents": [{"id": 9}]}
    route = respx.get(f"{BASE_URL}/api/v2/agents/pls").mock(
        return_value=httpx.Response(200, json={"data": agent})
    )
    assert client.get_agent_record("pls") == agent
    assert route.called


@respx.mock
def test_delete_agent(client):
    route = respx.delete(f"{BASE_URL}/api/v2/agents/pls").mock(return_value=httpx.Response(204))
    assert client.delete_agent("pls") is None
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_delete_agent_force(client):
    route = respx.delete(f"{BASE_URL}/api/v2/agents/3", params={"force": "true"}).mock(
        return_value=httpx.Response(204)
    )
    client.delete_agent(3, force=True)
    assert route.called


@respx.mock
def test_delete_agent_conflict_raises(client):
    respx.delete(f"{BASE_URL}/api/v2/agents/pls").mock(
        return_value=httpx.Response(409, json={"error": "a subagent has an active run"})
    )
    with pytest.raises(httpx.HTTPStatusError):
        client.delete_agent("pls")


@respx.mock
def test_restore_agent(client):
    restored = {**AGENT, "restored": ["a"], "skipped": []}
    route = respx.post(f"{BASE_URL}/api/v2/agents/pls/restore").mock(
        return_value=httpx.Response(200, json={"data": restored})
    )
    assert client.restore_agent("pls") == restored
    assert route.called


@respx.mock
def test_get_agent_definition(client):
    version = {"number": 2, "diff": {}, "summary": "no change", "inserted_at": "t", "definition": {"subagents": []}}
    route = respx.get(f"{BASE_URL}/api/v2/agents/pls/definition").mock(
        return_value=httpx.Response(200, json={"data": version})
    )
    assert client.get_agent_definition("pls") == version
    assert route.called


@respx.mock
def test_list_agent_versions(client):
    versions = [{"number": 2, "diff": {}, "summary": "s", "inserted_at": "t"}]
    route = respx.get(f"{BASE_URL}/api/v2/agents/pls/versions").mock(
        return_value=httpx.Response(200, json={"data": versions})
    )
    assert client.list_agent_versions("pls") == versions
    assert route.called


# --- Error Handling ---


@respx.mock
def test_error_handling_404(client):
    respx.get(f"{BASE_URL}/api/v2/subagents/999").mock(
        return_value=httpx.Response(404, json={"error": "not found"})
    )
    with pytest.raises(httpx.HTTPStatusError):
        client.get_agent(999)


@respx.mock
def test_error_handling_500(client):
    respx.get(f"{BASE_URL}/api/v2/subagents").mock(
        return_value=httpx.Response(500, json={"error": "internal"})
    )
    with pytest.raises(httpx.HTTPStatusError):
        client.list_agents()


def test_max_tokens_comes_from_the_task_or_falls_back():
    """A turn that reaches the ceiling comes back cut off, so the agent's
    own ceiling has to reach the worker."""
    from norns.client import DEFAULT_MAX_TOKENS, _max_tokens

    assert _max_tokens({"max_tokens": 32000}) == 32000
    assert _max_tokens({}) == DEFAULT_MAX_TOKENS
    assert _max_tokens({"max_tokens": None}) == DEFAULT_MAX_TOKENS
    assert _max_tokens({"max_tokens": 0}) == DEFAULT_MAX_TOKENS
    assert _max_tokens({"max_tokens": "lots"}) == DEFAULT_MAX_TOKENS
    assert DEFAULT_MAX_TOKENS > 4096


# --- Listing runs ---


def _run_json(run_id: int, status: str, agent_id: int = 1, waiting_for=None):
    return {
        "id": run_id,
        "subagent_id": agent_id,
        "status": status,
        "output": None,
        "conversation_id": None,
        "trigger_type": "schedule",
        "inserted_at": "2026-10-03T06:00:00Z",
        "waiting_for": waiting_for,
    }


@respx.mock
def test_list_runs(client):
    respx.get(f"{BASE_URL}/api/v2/runs").mock(
        return_value=httpx.Response(200, json={"data": [
            _run_json(3, "running"),
            _run_json(2, "completed"),
        ]})
    )
    runs = client.list_runs()
    assert [r.run_id for r in runs] == [3, 2]
    assert all(isinstance(r, RunResponse) for r in runs)


@respx.mock
def test_list_runs_passes_limit(client):
    route = respx.get(f"{BASE_URL}/api/v2/runs").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    client.list_runs(limit=200)
    assert route.calls[0].request.url.params["limit"] == "200"


@respx.mock
def test_list_runs_filters_by_status_and_agent(client):
    route = respx.get(f"{BASE_URL}/api/v2/runs").mock(
        return_value=httpx.Response(200, json={"data": [
            _run_json(5, "waiting", agent_id=7),
            _run_json(4, "waiting", agent_id=9),
            _run_json(3, "running", agent_id=7),
        ]})
    )
    assert [r.run_id for r in client.list_runs(status="waiting")] == [5, 4]
    assert [r.run_id for r in client.list_runs(agent_id=7)] == [5, 3]
    assert [r.run_id for r in client.list_runs(status="waiting", agent_id=7)] == [5]

    # The server does the filtering; the params go on the wire.
    params = route.calls[-1].request.url.params
    assert params["status"] == "waiting"
    assert params["subagent_id"] == "7"

    client.list_runs()
    unfiltered = route.calls[-1].request.url.params
    assert "status" not in unfiltered and "subagent_id" not in unfiltered


@respx.mock
def test_a_waiting_run_carries_its_question(client):
    """The reason list_runs exists: finding a parked run you have no handle on."""
    respx.get(f"{BASE_URL}/api/v2/runs").mock(
        return_value=httpx.Response(200, json={"data": [
            _run_json(11, "waiting", waiting_for={
                "question": "Ship the gard fix, or the in-flight marker?",
                "tool_call_id": "call_1",
            }),
        ]})
    )
    [run] = client.list_runs(status="waiting")
    assert run.is_waiting
    assert run.waiting_for.question.startswith("Ship the gard fix")


@respx.mock
def test_conversation_keys_are_escaped_in_the_path(client):
    """A key is one path segment: "?" or "#" in it must not change which
    conversation is addressed (deleting "a?b" must not delete "a")."""
    wrong = respx.delete(f"{BASE_URL}/api/v2/subagents/1/conversations/a").mock(
        return_value=httpx.Response(204)
    )
    right = respx.delete(url__regex=r"/conversations/a%3Fb%23c$").mock(
        return_value=httpx.Response(204)
    )
    client.delete_conversation(1, "a?b#c")
    assert right.called
    assert not wrong.called
    assert right.calls.last.request.url.raw_path == b"/api/v2/subagents/1/conversations/a%3Fb%23c"

    get = respx.get(url__regex=r"/conversations/slack%3AC1$").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 11, "subagent_id": 1, "key": "slack:C1",
        }})
    )
    assert client.get_conversation(1, "slack:C1").key == "slack:C1"
    assert get.calls.last.request.url.raw_path == b"/api/v2/subagents/1/conversations/slack%3AC1"


@pytest.mark.parametrize("key", ["..", ".", "", "a/b", "../../runs/1"])
@respx.mock(assert_all_called=False)
def test_a_conversation_key_cannot_escape_its_path_segment(respx_mock, client, key):
    """quote() keeps "..", and the URL is normalised before sending, so
    delete_conversation(1, "..") would DELETE /api/v2/subagents/1 — the agent."""
    agent = respx_mock.delete(f"{BASE_URL}/api/v2/subagents/1").mock(return_value=httpx.Response(204))
    anything = respx_mock.route().mock(return_value=httpx.Response(204))
    with pytest.raises(ValueError, match="path segment"):
        client.delete_conversation(1, key)
    with pytest.raises(ValueError, match="path segment"):
        client.get_conversation(1, key)
    assert not agent.called
    assert not anything.called


@pytest.mark.parametrize("call", [
    lambda c: c.get_run(".."),
    lambda c: c.get_events("../agents/1"),
    lambda c: c.reply("..", "yes"),
    lambda c: c.delete_subagent(".."),
    lambda c: c.restore_subagent(".."),
    lambda c: c.get_subagent_status(".."),
    lambda c: c.list_subagent_runs(".."),
    lambda c: c.get_agent_record(".."),
    lambda c: c.delete_agent(".."),
    lambda c: c.restore_agent(".."),
    lambda c: c.get_agent_definition(".."),
    lambda c: c.list_agent_versions(".."),
    lambda c: c.retry_run(".."),
    lambda c: c.cancel_run(".."),
    lambda c: c.run_summary(".."),
    lambda c: c.fork_run("..", 1),
    lambda c: c.get_run_webhook(".."),
    lambda c: c.update_run_webhook("..", enabled=False),
    lambda c: c.delete_run_webhook(".."),
    lambda c: c.test_run_webhook(".."),
    lambda c: c.get_connection(".."),
    lambda c: c.update_connection("..", enabled=False),
    lambda c: c.delete_connection(".."),
    lambda c: c.list_connection_messages(".."),
    lambda c: c.create_connection_route("..", "triage"),
    lambda c: c.delete_connection_route("..", 3),
    lambda c: c.delete_connection_route(3, ".."),
    lambda c: c.get_oauth_provider(".."),
    lambda c: c.update_oauth_provider("..", name="x"),
    lambda c: c.delete_oauth_provider(".."),
    lambda c: c.delete_oauth_grant(".."),
    lambda c: c.get_credential(".."),
    lambda c: c.update_credential("..", hosts=["a.com"]),
    lambda c: c.delete_credential(".."),
    lambda c: c.get_trigger(".."),
    lambda c: c.update_trigger("..", enabled=False),
    lambda c: c.delete_trigger(".."),
    lambda c: c.fire_trigger(".."),
    lambda c: c.get_hook(".."),
    lambda c: c.update_hook("..", enabled=False),
    lambda c: c.delete_hook(".."),
    lambda c: c.get_session(".."),
    lambda c: c.update_session("..", "t"),
    lambda c: c.delete_session(".."),
    lambda c: c.restore_session(".."),
    lambda c: c.delete_key(".."),
    lambda c: c.rotate_key(".."),
    lambda c: c.delete_creator_key(".."),
    lambda c: c.rotate_creator_key(".."),
    lambda c: c.get_creator_key(".."),
    lambda c: c.set_creator_key_caps("..", daily_usd=1),
    lambda c: c.get_serverless_worker(".."),
    lambda c: c.update_serverless_worker("..", enabled=False),
    lambda c: c.delete_serverless_worker(".."),
    lambda c: c.wake_serverless_worker(".."),
    lambda c: c.list_run_groups(".."),
    lambda c: c.create_run_group(".."),
    lambda c: c.get_run_group("..", 3),
    lambda c: c.get_run_group(3, ".."),
    lambda c: c.update_run_group("..", 3, name="x"),
    lambda c: c.list_run_group_runs("..", 3),
    lambda c: c.close_run_group(3, ".."),
    lambda c: c.cancel_run_group("..", 3),
])
@respx.mock(assert_all_called=False)
def test_ids_in_paths_cannot_escape_their_segment(respx_mock, client, call):
    """Every caller-supplied id put into a path is checked, not just keys.
    (A string agent is looked up by name, so only the server's id reaches
    the path.)"""
    anything = respx_mock.route().mock(return_value=httpx.Response(204))
    with pytest.raises(ValueError):
        call(client)
    assert not anything.called


def test_segment_escapes_everything():
    from norns.client import _segment

    assert _segment(7) == "7"
    assert _segment("a b:c@d%e?f#g") == "a%20b%3Ac%40d%25e%3Ff%23g"
    assert _segment("...") == "..."
    assert _segment("v1.2") == "v1.2"


@respx.mock
def test_send_message_wait_follows_a_superseded_run(client):
    """Under steer a newer message takes over: wait for the run that answers."""
    post = respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 42, "status": "accepted"})
    )
    respx.get(f"{BASE_URL}/api/v2/runs/42").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 42, "status": "superseded", "output": None, "superseded_by_run_id": 43,
            "subagent_id": 1, "conversation_id": 1, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }})
    )
    respx.get(f"{BASE_URL}/api/v2/runs/43").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 43, "status": "completed", "output": "Both answered",
            "subagent_id": 1, "conversation_id": 1, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }})
    )

    result = client.send_message(1, "in paris", wait=True, timeout=5, input_policy="steer")
    assert (result.run_id, result.status, result.output) == (43, "completed", "Both answered")
    assert json.loads(post.calls[0].request.content)["input_policy"] == "steer"


@respx.mock
def test_send_message_wait_stops_on_an_interrupted_run(client):
    respx.post(f"{BASE_URL}/api/v2/subagents/1/messages").mock(
        return_value=httpx.Response(202, json={"run_id": 42, "status": "accepted"})
    )
    respx.get(f"{BASE_URL}/api/v2/runs/42").mock(
        return_value=httpx.Response(200, json={"data": {
            "id": 42, "status": "superseded", "output": None, "superseded_by_run_id": None,
            "subagent_id": 1, "conversation_id": 1, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }})
    )

    result = client.send_message(1, "stop", wait=True, timeout=5)
    assert result.is_superseded and result.output is None


@respx.mock
def test_delete_subagent_archives_without_force(client):
    route = respx.delete(f"{BASE_URL}/api/v2/subagents/7").mock(return_value=httpx.Response(204))
    assert client.delete_subagent(7) is None
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_delete_subagent_force_sends_the_param(client):
    route = respx.delete(f"{BASE_URL}/api/v2/subagents/7").mock(return_value=httpx.Response(204))
    client.delete_subagent(7, force=True)
    assert dict(route.calls.last.request.url.params) == {"force": "true"}


@respx.mock
def test_delete_subagent_conflict_raises(client):
    respx.delete(f"{BASE_URL}/api/v2/subagents/7").mock(return_value=httpx.Response(409, json={}))
    with pytest.raises(httpx.HTTPStatusError):
        client.delete_subagent(7)


@respx.mock
def test_restore_subagent(client):
    route = respx.post(f"{BASE_URL}/api/v2/subagents/7/restore").mock(
        return_value=httpx.Response(200, json={"data": {"id": 7, "name": "bot"}})
    )
    assert client.restore_subagent(7) == {"id": 7, "name": "bot"}
    assert route.calls.last.request.content == b""


@respx.mock
def test_get_subagent_status(client):
    route = respx.get(f"{BASE_URL}/api/v2/subagents/7/status").mock(
        return_value=httpx.Response(200, json={"data": {"status": "stopped", "subagent_id": 7}})
    )
    assert client.get_subagent_status(7) == {"status": "stopped", "subagent_id": 7}
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_list_subagent_runs(client):
    route = respx.get(f"{BASE_URL}/api/v2/subagents/7/runs").mock(
        return_value=httpx.Response(200, json={"data": [{
            "id": 42, "status": "completed", "output": "hi", "subagent_id": 7,
            "conversation_id": 1, "trigger_type": "message",
            "inserted_at": "2025-01-01T00:00:00Z",
        }]})
    )
    runs = client.list_subagent_runs(7)
    assert [(r.run_id, r.status, r.agent_id) for r in runs] == [(42, "completed", 7)]
    assert route.calls.last.request.url.query == b""


# --- Tools ---


@respx.mock
def test_list_tools_keeps_meta(client):
    body = {"data": [{"name": "search"}], "meta": {"workers": 0, "llm_available": False}}
    route = respx.get(f"{BASE_URL}/api/v2/tools").mock(return_value=httpx.Response(200, json=body))
    assert client.list_tools() == body
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_tools_health_sends_only_given_params(client):
    body = {"data": [{"tool": "search", "calls": 3}], "meta": {"days": 7}}
    route = respx.get(f"{BASE_URL}/api/v2/tools/health").mock(return_value=httpx.Response(200, json=body))
    assert client.tools_health() == body
    assert route.calls.last.request.url.query == b""
    client.tools_health(days=30, subagent_id=7)
    assert dict(route.calls.last.request.url.params) == {"days": "30", "subagent_id": "7"}
    client.tools_health(days=1)
    assert dict(route.calls.last.request.url.params) == {"days": "1"}


# --- Run webhooks ---


@respx.mock
def test_create_run_webhook(client):
    route = respx.post(f"{BASE_URL}/api/v2/run_webhooks").mock(
        return_value=httpx.Response(201, json={"data": {"id": 5, "secret": "whsec_x"}})
    )
    assert client.create_run_webhook("https://example.com/hook") == {"id": 5, "secret": "whsec_x"}
    assert json.loads(route.calls.last.request.content) == {"url": "https://example.com/hook"}

    client.create_run_webhook(
        "https://example.com/hook", events=["run.failed"], enabled=False, agent="support-bot"
    )
    body = json.loads(route.calls.last.request.content)
    assert body == {
        "url": "https://example.com/hook",
        "events": ["run.failed"],
        "enabled": False,
        "agent": "support-bot",
    }
    assert "secret" not in body


@respx.mock
def test_list_run_webhooks(client):
    route = respx.get(f"{BASE_URL}/api/v2/run_webhooks").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 5}]})
    )
    assert client.list_run_webhooks() == [{"id": 5}]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_get_run_webhook(client):
    respx.get(f"{BASE_URL}/api/v2/run_webhooks/5").mock(
        return_value=httpx.Response(200, json={"data": {"id": 5}})
    )
    assert client.get_run_webhook(5) == {"id": 5}


@respx.mock
def test_update_run_webhook_sends_only_given_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/run_webhooks/5").mock(
        return_value=httpx.Response(200, json={"data": {"id": 5, "enabled": False}})
    )
    assert client.update_run_webhook(5, enabled=False) == {"id": 5, "enabled": False}
    assert json.loads(route.calls.last.request.content) == {"enabled": False}
    client.update_run_webhook(5, url="https://example.com/new", events=["run.completed"])
    assert json.loads(route.calls.last.request.content) == {
        "url": "https://example.com/new",
        "events": ["run.completed"],
    }


@respx.mock
def test_delete_run_webhook_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/run_webhooks/5").mock(return_value=httpx.Response(204))
    assert client.delete_run_webhook(5) is None
    assert route.called


@respx.mock
def test_test_run_webhook_delivered(client):
    route = respx.post(f"{BASE_URL}/api/v2/run_webhooks/5/test").mock(
        return_value=httpx.Response(200, json={"data": {"status": "delivered"}})
    )
    assert client.test_run_webhook(5) == {"status": "delivered"}
    assert route.calls.last.request.content == b""


@respx.mock
def test_test_run_webhook_returns_the_502_result(client):
    route = respx.post(f"{BASE_URL}/api/v2/run_webhooks/5/test")
    route.mock(return_value=httpx.Response(
        502, json={"data": {"status": "rejected", "http_status": 500}}))
    assert client.test_run_webhook(5) == {"status": "rejected", "http_status": 500}
    route.mock(return_value=httpx.Response(
        502, json={"data": {"status": "unreachable", "error": "econnrefused"}}))
    assert client.test_run_webhook(5) == {"status": "unreachable", "error": "econnrefused"}


@respx.mock
def test_test_run_webhook_raises_on_other_errors(client):
    route = respx.post(f"{BASE_URL}/api/v2/run_webhooks/5/test")
    route.mock(return_value=httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(httpx.HTTPStatusError):
        client.test_run_webhook(5)
    route.mock(return_value=httpx.Response(401, json={"error": "unauthorized"}))
    with pytest.raises(httpx.HTTPStatusError):
        client.test_run_webhook(5)
    # A 502 from a proxy, with no test result in it, is an error too.
    route.mock(return_value=httpx.Response(502, text="Bad Gateway"))
    with pytest.raises(httpx.HTTPStatusError):
        client.test_run_webhook(5)


@respx.mock
def test_list_connectors(client):
    route = respx.get(f"{BASE_URL}/api/v2/connectors").mock(
        return_value=httpx.Response(200, json={"data": [{"name": "slack"}]}))
    assert client.list_connectors() == [{"name": "slack"}]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_create_connection_sends_only_given_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/connections").mock(
        return_value=httpx.Response(201, json={"data": {"id": 4}}))
    assert client.create_connection("support", "slack") == {"id": 4}
    assert json.loads(route.calls.last.request.content) == {"name": "support", "connector": "slack"}
    client.create_connection(
        "support", "slack", config={"channel": "c1"}, enabled=False, hosted=True,
        secrets={"token": "xoxb"}, agent="support-bot",
    )
    assert json.loads(route.calls.last.request.content) == {
        "name": "support", "connector": "slack", "config": {"channel": "c1"},
        "enabled": False, "hosted": True, "secrets": {"token": "xoxb"}, "agent": "support-bot",
    }


@respx.mock
def test_list_connections(client):
    route = respx.get(f"{BASE_URL}/api/v2/connections").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 4}]}))
    assert client.list_connections() == [{"id": 4}]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_get_connection(client):
    respx.get(f"{BASE_URL}/api/v2/connections/4").mock(
        return_value=httpx.Response(200, json={"data": {"id": 4, "bindings": []}}))
    assert client.get_connection(4) == {"id": 4, "bindings": []}


@respx.mock
def test_update_connection_sends_agent_only_when_given(client):
    route = respx.patch(f"{BASE_URL}/api/v2/connections/4").mock(
        return_value=httpx.Response(200, json={"data": {"id": 4}}))
    assert client.update_connection(4, enabled=False) == {"id": 4}
    assert json.loads(route.calls.last.request.content) == {"enabled": False}
    client.update_connection(4, agent="")
    assert json.loads(route.calls.last.request.content) == {"agent": ""}
    client.update_connection(4, agent=None)
    assert json.loads(route.calls.last.request.content) == {"agent": None}
    client.update_connection(
        4, name="n", config={"a": 1}, hosted=False, secrets={"k": "v"}, agent="support-bot")
    assert json.loads(route.calls.last.request.content) == {
        "name": "n", "config": {"a": 1}, "hosted": False, "secrets": {"k": "v"}, "agent": "support-bot",
    }


@respx.mock
def test_delete_connection_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/connections/4").mock(return_value=httpx.Response(204))
    assert client.delete_connection(4) is None
    assert route.called


@respx.mock
def test_list_connection_messages(client):
    route = respx.get(f"{BASE_URL}/api/v2/connections/4/messages").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 1}]}))
    assert client.list_connection_messages(4) == [{"id": 1}]
    assert route.calls.last.request.url.query == b""
    client.list_connection_messages(4, limit=10)
    assert route.calls.last.request.url.params["limit"] == "10"


@respx.mock
def test_create_connection_route(client):
    route = respx.post(f"{BASE_URL}/api/v2/connections/4/routes").mock(
        return_value=httpx.Response(201, json={"data": {"id": 9}}))
    assert client.create_connection_route(4, "triage") == {"id": 9}
    assert json.loads(route.calls.last.request.content) == {"subagent": "triage"}
    client.create_connection_route(
        4, "triage", agent="support-bot", match={"channel": "c1"}, conversation="thread")
    assert json.loads(route.calls.last.request.content) == {
        "subagent": "triage", "agent": "support-bot", "match": {"channel": "c1"}, "conversation": "thread",
    }
    route.mock(return_value=httpx.Response(422, json={"error": {"subagent": ["is not a live subagent"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.create_connection_route(4, "nope")


@respx.mock
def test_delete_connection_route_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/connections/4/routes/9").mock(return_value=httpx.Response(204))
    assert client.delete_connection_route(4, 9) is None
    assert route.called


# --- OAuth providers ---


@respx.mock
def test_create_oauth_provider_sends_only_given_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/oauth/providers").mock(
        return_value=httpx.Response(201, json={"data": {"id": 1, "client_secret_set": True}}))
    assert client.create_oauth_provider(preset="github", client_id="cid", client_secret="s3") == {
        "id": 1, "client_secret_set": True}
    assert json.loads(route.calls.last.request.content) == {
        "preset": "github", "client_id": "cid", "client_secret": "s3"}


@respx.mock
def test_create_oauth_provider_with_all_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/oauth/providers").mock(
        return_value=httpx.Response(201, json={"data": {"id": 2}}))
    client.create_oauth_provider(
        "acme", preset="google", authorize_url="https://a/auth", token_url="https://a/token",
        userinfo_url="https://a/me", client_id="cid", client_secret="s3",
        scopes=["a", "b"], auth_params={"prompt": "consent"}, agent="support-bot")
    assert json.loads(route.calls.last.request.content) == {
        "name": "acme", "preset": "google", "authorize_url": "https://a/auth",
        "token_url": "https://a/token", "userinfo_url": "https://a/me", "client_id": "cid",
        "client_secret": "s3", "scopes": ["a", "b"], "auth_params": {"prompt": "consent"},
        "agent": "support-bot"}
    route.mock(return_value=httpx.Response(422, json={"error": {"client_id": ["can't be blank"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.create_oauth_provider("x")


@respx.mock
def test_list_oauth_providers(client):
    route = respx.get(f"{BASE_URL}/api/v2/oauth/providers").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 1}]}))
    assert client.list_oauth_providers() == [{"id": 1}]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_get_oauth_provider(client):
    respx.get(f"{BASE_URL}/api/v2/oauth/providers/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3}}))
    assert client.get_oauth_provider(3) == {"id": 3}


@respx.mock
def test_get_oauth_provider_404(client):
    respx.get(f"{BASE_URL}/api/v2/oauth/providers/9").mock(
        return_value=httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(httpx.HTTPStatusError):
        client.get_oauth_provider(9)


@respx.mock
def test_update_oauth_provider_sends_only_given_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/oauth/providers/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3}}))
    assert client.update_oauth_provider(3) == {"id": 3}
    assert json.loads(route.calls.last.request.content) == {}
    client.update_oauth_provider(3, client_secret="new", scopes=[])
    assert json.loads(route.calls.last.request.content) == {"client_secret": "new", "scopes": []}


@respx.mock
def test_update_oauth_provider_with_all_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/oauth/providers/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3}}))
    client.update_oauth_provider(
        3, name="n", authorize_url="https://a/auth", token_url="https://a/token",
        userinfo_url="https://a/me", client_id="c", client_secret="s",
        scopes=["x"], auth_params={})
    assert json.loads(route.calls.last.request.content) == {
        "name": "n", "authorize_url": "https://a/auth", "token_url": "https://a/token",
        "userinfo_url": "https://a/me", "client_id": "c", "client_secret": "s",
        "scopes": ["x"], "auth_params": {}}


@respx.mock
def test_update_oauth_provider_sends_userinfo_url_null_only_when_given(client):
    route = respx.patch(f"{BASE_URL}/api/v2/oauth/providers/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3}}))
    client.update_oauth_provider(3, name="n")
    assert "userinfo_url" not in json.loads(route.calls.last.request.content)
    client.update_oauth_provider(3, userinfo_url=None)
    assert json.loads(route.calls.last.request.content) == {"userinfo_url": None}


@respx.mock
def test_delete_oauth_provider_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/oauth/providers/3").mock(return_value=httpx.Response(204))
    assert client.delete_oauth_provider(3) is None
    assert route.called


# --- OAuth grants ---


@respx.mock
def test_list_oauth_grants(client):
    route = respx.get(f"{BASE_URL}/api/v2/oauth/grants").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 5, "status": "active"}]}))
    assert client.list_oauth_grants() == [{"id": 5, "status": "active"}]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_delete_oauth_grant_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/oauth/grants/5").mock(return_value=httpx.Response(204))
    assert client.delete_oauth_grant(5) is None
    assert route.called


# --- Credentials ---


@respx.mock
def test_create_credential_sends_only_given_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/credentials").mock(
        return_value=httpx.Response(201, json={"data": {"id": 1, "secret_set": True}}))
    assert client.create_credential("stripe", hosts=["api.stripe.com"], secret="sk") == {
        "id": 1, "secret_set": True}
    assert json.loads(route.calls.last.request.content) == {
        "name": "stripe", "hosts": ["api.stripe.com"], "secret": "sk"}


@respx.mock
def test_create_credential_with_all_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/credentials").mock(
        return_value=httpx.Response(201, json={"data": {"id": 2}}))
    client.create_credential(
        "gh", hosts=["api.github.com"], oauth_provider="github", kind="github_app",
        app_id="123", secret="pem", agent=4)
    assert json.loads(route.calls.last.request.content) == {
        "name": "gh", "hosts": ["api.github.com"], "oauth_provider": "github",
        "kind": "github_app", "app_id": "123", "secret": "pem", "agent": 4}
    route.mock(return_value=httpx.Response(422, json={"error": {"hosts": ["name at least one host"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.create_credential("x")


@respx.mock
def test_list_credentials(client):
    route = respx.get(f"{BASE_URL}/api/v2/credentials").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 1}]}))
    assert client.list_credentials() == [{"id": 1}]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_get_credential(client):
    respx.get(f"{BASE_URL}/api/v2/credentials/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3}}))
    assert client.get_credential(3) == {"id": 3}


@respx.mock
def test_update_credential_sends_only_given_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/credentials/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3}}))
    assert client.update_credential(3, secret="rotated") == {"id": 3}
    assert json.loads(route.calls.last.request.content) == {"secret": "rotated"}
    client.update_credential(3, hosts=["a.com"], app_id="9", secret="s")
    assert json.loads(route.calls.last.request.content) == {
        "hosts": ["a.com"], "app_id": "9", "secret": "s"}
    client.update_credential(3)
    assert json.loads(route.calls.last.request.content) == {}


@respx.mock
def test_delete_credential_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/credentials/3").mock(return_value=httpx.Response(204))
    assert client.delete_credential(3) is None
    assert route.called


# --- Triggers ---


@respx.mock
def test_create_trigger_sends_only_given_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/triggers").mock(
        return_value=httpx.Response(201, json={"data": {"id": 4}}))
    assert client.create_trigger(7, "nightly", "run the report", cron="@daily") == {"id": 4}
    assert route.calls.last.request.method == "POST"
    assert json.loads(route.calls.last.request.content) == {
        "subagent_id": 7, "name": "nightly", "message": "run the report", "cron": "@daily"}

    client.create_trigger(
        7, "on-push", "handle it", kind="event", timezone="Europe/Oslo", event="push.main",
        event_filter={"repo": "norns", "draft": False, "n": None}, conversation_key="k",
        enabled=False, fire_at="2030-01-01T00:00:00Z",
        post_to={"connection": "slack", "chat": "C1"})
    assert json.loads(route.calls.last.request.content) == {
        "subagent_id": 7, "name": "on-push", "message": "handle it", "kind": "event",
        "timezone": "Europe/Oslo", "event": "push.main",
        "event_filter": {"repo": "norns", "draft": False, "n": None}, "conversation_key": "k",
        "enabled": False, "fire_at": "2030-01-01T00:00:00Z",
        "post_to": {"connection": "slack", "chat": "C1"}}


@respx.mock
def test_create_trigger_raises_on_422(client):
    respx.post(f"{BASE_URL}/api/v2/triggers").mock(
        return_value=httpx.Response(422, json={"error": {"cron": ["can't be blank"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.create_trigger(7, "nightly", "go")


@respx.mock
def test_list_triggers(client):
    route = respx.get(f"{BASE_URL}/api/v2/triggers").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 4}]}))
    assert client.list_triggers() == [{"id": 4}]
    assert route.calls.last.request.url.query == b""
    client.list_triggers(subagent_id=7)
    assert route.calls.last.request.url.params["subagent_id"] == "7"


@respx.mock
def test_get_trigger(client):
    route = respx.get(f"{BASE_URL}/api/v2/triggers/4").mock(
        return_value=httpx.Response(200, json={"data": {"id": 4}}))
    assert client.get_trigger(4) == {"id": 4}
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_update_trigger_sends_only_given_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/triggers/4").mock(
        return_value=httpx.Response(200, json={"data": {"id": 4, "enabled": False}}))
    assert client.update_trigger(4, enabled=False) == {"id": 4, "enabled": False}
    assert route.calls.last.request.method == "PATCH"
    assert json.loads(route.calls.last.request.content) == {"enabled": False}
    client.update_trigger(4)
    assert json.loads(route.calls.last.request.content) == {}
    client.update_trigger(
        4, name="n", kind="schedule", cron="0 9 * * 1", timezone="Etc/UTC", event="e.x",
        event_filter={"a": 1}, message="m", conversation_key="k", fire_at="2030-01-01T00:00:00Z",
        post_to={"connection": 1, "chat": "C1"})
    assert json.loads(route.calls.last.request.content) == {
        "name": "n", "kind": "schedule", "cron": "0 9 * * 1", "timezone": "Etc/UTC",
        "event": "e.x", "event_filter": {"a": 1}, "message": "m", "conversation_key": "k",
        "fire_at": "2030-01-01T00:00:00Z", "post_to": {"connection": 1, "chat": "C1"}}


@respx.mock
def test_update_trigger_sends_null_for_none_on_clearable_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/triggers/4").mock(
        return_value=httpx.Response(200, json={"data": {"id": 4}}))
    client.update_trigger(4, post_to=None)
    assert json.loads(route.calls.last.request.content) == {"post_to": None}
    client.update_trigger(4, cron=None, event=None, conversation_key=None, fire_at=None)
    assert json.loads(route.calls.last.request.content) == {
        "cron": None, "event": None, "conversation_key": None, "fire_at": None}


@respx.mock
def test_delete_trigger_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/triggers/4").mock(return_value=httpx.Response(204))
    assert client.delete_trigger(4) is None
    assert route.called


@respx.mock
def test_fire_trigger_returns_the_whole_body(client):
    route = respx.post(f"{BASE_URL}/api/v2/triggers/4/fire").mock(
        return_value=httpx.Response(202, json={"status": "accepted", "run_id": 99}))
    assert client.fire_trigger(4) == {"status": "accepted", "run_id": 99}
    assert route.calls.last.request.method == "POST"
    assert route.calls.last.request.content == b""


@respx.mock
def test_fire_trigger_raises_when_the_agent_is_busy(client):
    respx.post(f"{BASE_URL}/api/v2/triggers/4/fire").mock(
        return_value=httpx.Response(409, json={"error": "agent is busy"}))
    with pytest.raises(httpx.HTTPStatusError) as exc:
        client.fire_trigger(4)
    assert exc.value.response.status_code == 409


# --- Events ---


@respx.mock
def test_send_event_returns_the_whole_body(client):
    result = {"status": "accepted", "event": "push.main", "fired": [{"trigger_id": 4, "run_id": 9}],
              "skipped": []}
    route = respx.post(f"{BASE_URL}/api/v2/events").mock(
        return_value=httpx.Response(202, json=result))
    assert client.send_event("push.main") == result
    assert route.calls.last.request.method == "POST"
    assert json.loads(route.calls.last.request.content) == {"event": "push.main"}
    client.send_event("push.main", {"repo": "norns"})
    assert json.loads(route.calls.last.request.content) == {
        "event": "push.main", "payload": {"repo": "norns"}}


@respx.mock
def test_list_events(client):
    route = respx.get(f"{BASE_URL}/api/v2/events").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 1, "deliveries": []}]}))
    assert client.list_events() == [{"id": 1, "deliveries": []}]
    assert route.calls.last.request.method == "GET"
    assert route.calls.last.request.url.path == "/api/v2/events"
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_list_events_passes_event_and_limit(client):
    route = respx.get(f"{BASE_URL}/api/v2/events").mock(
        return_value=httpx.Response(200, json={"data": []}))
    assert client.list_events(event="push.main", limit=5) == []
    params = route.calls.last.request.url.params
    assert params["event"] == "push.main"
    assert params["limit"] == "5"


@respx.mock
def test_send_event_raises_on_422(client):
    respx.post(f"{BASE_URL}/api/v2/events").mock(
        return_value=httpx.Response(422, json={"error": {"event": ["is required"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.send_event("Bad Name")


# --- Hooks ---


@respx.mock
def test_create_hook_sends_only_given_fields(client):
    hook = {"id": 2, "token": "tok", "path": "/hooks/tok"}
    route = respx.post(f"{BASE_URL}/api/v2/hooks").mock(
        return_value=httpx.Response(201, json={"data": hook}))
    assert client.create_hook(7, "github") == hook
    assert route.calls.last.request.method == "POST"
    body = json.loads(route.calls.last.request.content)
    assert body == {"subagent_id": 7, "name": "github"}
    assert "token" not in body

    client.create_hook(
        7, "github", message_path="$.head_commit.message", conversation_key_path="$.repository.id",
        signature_type="github", signing_secret="s3cret", enabled=False)
    assert json.loads(route.calls.last.request.content) == {
        "subagent_id": 7, "name": "github", "message_path": "$.head_commit.message",
        "conversation_key_path": "$.repository.id", "signature_type": "github",
        "signing_secret": "s3cret", "enabled": False}


@respx.mock
def test_create_hook_raises_on_422(client):
    respx.post(f"{BASE_URL}/api/v2/hooks").mock(
        return_value=httpx.Response(422, json={"error": {"signing_secret": ["can't be blank"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.create_hook(7, "github", signature_type="github")


@respx.mock
def test_list_hooks(client):
    route = respx.get(f"{BASE_URL}/api/v2/hooks").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 2}]}))
    assert client.list_hooks() == [{"id": 2}]
    assert route.calls.last.request.url.query == b""


@respx.mock
def test_get_hook(client):
    route = respx.get(f"{BASE_URL}/api/v2/hooks/2").mock(
        return_value=httpx.Response(200, json={"data": {"id": 2}}))
    assert client.get_hook(2) == {"id": 2}
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_update_hook_sends_only_given_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/hooks/2").mock(
        return_value=httpx.Response(200, json={"data": {"id": 2}}))
    assert client.update_hook(2, enabled=False) == {"id": 2}
    assert route.calls.last.request.method == "PATCH"
    assert json.loads(route.calls.last.request.content) == {"enabled": False}
    client.update_hook(2)
    assert json.loads(route.calls.last.request.content) == {}
    client.update_hook(
        2, name="n", message_path="$.m", conversation_key_path="$.c", signature_type="stripe",
        signing_secret="rotated")
    body = json.loads(route.calls.last.request.content)
    assert body == {"name": "n", "message_path": "$.m", "conversation_key_path": "$.c",
                    "signature_type": "stripe", "signing_secret": "rotated"}
    assert "token" not in body and "subagent_id" not in body


@respx.mock
def test_update_hook_sends_null_for_none_on_clearable_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/hooks/2").mock(
        return_value=httpx.Response(200, json={"data": {"id": 2}}))
    client.update_hook(2, message_path=None)
    assert json.loads(route.calls.last.request.content) == {"message_path": None}
    client.update_hook(2, conversation_key_path=None)
    assert json.loads(route.calls.last.request.content) == {"conversation_key_path": None}


@respx.mock
def test_delete_hook_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/hooks/2").mock(return_value=httpx.Response(204))
    assert client.delete_hook(2) is None
    assert route.called


@respx.mock
def test_list_sessions_sends_only_given_params(client):
    route = respx.get(f"{BASE_URL}/api/v2/sessions").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "k1"}]}))
    assert client.list_sessions() == [{"id": "k1"}]
    assert route.calls.last.request.method == "GET"
    assert dict(route.calls.last.request.url.params) == {}
    client.list_sessions(limit=5, archived=True, subagents=False)
    assert dict(route.calls.last.request.url.params) == {
        "limit": "5", "archived": "true", "subagents": "false"}
    client.list_sessions(archived=False)
    assert dict(route.calls.last.request.url.params) == {"archived": "false"}


@respx.mock
def test_get_session(client):
    route = respx.get(f"{BASE_URL}/api/v2/sessions/7").mock(
        return_value=httpx.Response(200, json={"data": {"id": 7, "messages": [], "runs": []}}))
    assert client.get_session(7) == {"id": 7, "messages": [], "runs": []}
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_update_session_sends_title_and_null(client):
    route = respx.patch(f"{BASE_URL}/api/v2/sessions/7").mock(
        return_value=httpx.Response(200, json={"data": {"id": 7, "title": "New"}}))
    assert client.update_session(7, "New") == {"id": 7, "title": "New"}
    assert route.calls.last.request.method == "PATCH"
    assert json.loads(route.calls.last.request.content) == {"title": "New"}
    client.update_session(7, None)
    assert json.loads(route.calls.last.request.content) == {"title": None}


@respx.mock
def test_delete_session_archives_and_returns_none(client):
    route = respx.delete(f"{BASE_URL}/api/v2/sessions/7").mock(return_value=httpx.Response(204))
    assert client.delete_session(7) is None
    assert route.calls.last.request.method == "DELETE"
    assert dict(route.calls.last.request.url.params) == {}
    assert client.delete_session(7, force=True) is None
    assert dict(route.calls.last.request.url.params) == {"force": "true"}


@respx.mock
def test_delete_session_raises_on_active_run(client):
    respx.delete(f"{BASE_URL}/api/v2/sessions/7").mock(
        return_value=httpx.Response(409, json={"error": "session has an active run"}))
    with pytest.raises(httpx.HTTPStatusError):
        client.delete_session(7)


@respx.mock
def test_restore_session(client):
    route = respx.post(f"{BASE_URL}/api/v2/sessions/7/restore").mock(
        return_value=httpx.Response(200, json={"data": {"id": 7, "archived_at": None}}))
    assert client.restore_session(7) == {"id": 7, "archived_at": None}
    assert route.calls.last.request.method == "POST"
    assert route.calls.last.request.content == b""


@respx.mock
def test_create_key_returns_token(client):
    scope = {"kind": "api", "agents": "created"}
    route = respx.post(f"{BASE_URL}/api/v2/keys").mock(return_value=httpx.Response(
        201, json={"data": {"name": "ci", "scope": scope, "inserted_at": "t", "token": "nrn_x"}}))
    key = client.create_key("ci", scope)
    assert key["token"] == "nrn_x"
    assert route.calls.last.request.method == "POST"
    assert json.loads(route.calls.last.request.content) == {"name": "ci", "scope": scope}


@respx.mock
def test_create_key_raises_on_duplicate_name(client):
    respx.post(f"{BASE_URL}/api/v2/keys").mock(
        return_value=httpx.Response(422, json={"errors": {"name": ["has already been taken"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.create_key("ci", {"kind": "api", "agents": "all"})


@respx.mock
def test_list_keys(client):
    route = respx.get(f"{BASE_URL}/api/v2/keys").mock(
        return_value=httpx.Response(200, json={"data": [{"name": "ci"}]}))
    assert client.list_keys() == [{"name": "ci"}]
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_delete_key_by_name_returns_none(client):
    route = respx.delete(f"{BASE_URL}/api/v2/keys/my%20key").mock(return_value=httpx.Response(204))
    assert client.delete_key("my key") is None
    assert route.calls.last.request.method == "DELETE"


@respx.mock
def test_list_workers(client):
    route = respx.get(f"{BASE_URL}/api/v2/workers").mock(
        return_value=httpx.Response(200, json={"data": [{"worker_id": "w1"}]}))
    assert client.list_workers() == [{"worker_id": "w1"}]
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_create_serverless_worker_sends_only_given_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/serverless_workers").mock(
        return_value=httpx.Response(201, json={"data": {"id": 3, "secret": "s3"}}))
    assert client.create_serverless_worker("w1", "https://w.example/wake") == {"id": 3, "secret": "s3"}
    assert route.calls.last.request.method == "POST"
    assert json.loads(route.calls.last.request.content) == {
        "worker_id": "w1", "wake_url": "https://w.example/wake"}

    tools = [{"name": "t", "description": "d", "input_schema": {"type": "object"}, "pack": "p"}]
    client.create_serverless_worker(
        "w1", "https://w.example/wake", tools=tools, capabilities=["llm", "tools"],
        enabled=False, agents="all")
    body = json.loads(route.calls.last.request.content)
    assert body == {
        "worker_id": "w1", "wake_url": "https://w.example/wake", "tools": tools,
        "capabilities": ["llm", "tools"], "enabled": False, "agents": "all"}
    assert "secret" not in body


@respx.mock
def test_create_serverless_worker_raises_on_422(client):
    respx.post(f"{BASE_URL}/api/v2/serverless_workers").mock(
        return_value=httpx.Response(422, json={"error": {"worker_id": ["has already been taken"]}}))
    with pytest.raises(httpx.HTTPStatusError):
        client.create_serverless_worker("w1", "https://w.example/wake")


@respx.mock
def test_list_serverless_workers(client):
    route = respx.get(f"{BASE_URL}/api/v2/serverless_workers").mock(
        return_value=httpx.Response(200, json={"data": [{"id": 3, "awake": False}]}))
    assert client.list_serverless_workers() == [{"id": 3, "awake": False}]
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_get_serverless_worker(client):
    route = respx.get(f"{BASE_URL}/api/v2/serverless_workers/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3}}))
    assert client.get_serverless_worker(3) == {"id": 3}
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_get_serverless_worker_raises_on_404(client):
    respx.get(f"{BASE_URL}/api/v2/serverless_workers/9").mock(
        return_value=httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(httpx.HTTPStatusError):
        client.get_serverless_worker(9)


@respx.mock
def test_update_serverless_worker_sends_only_given_fields(client):
    route = respx.patch(f"{BASE_URL}/api/v2/serverless_workers/3").mock(
        return_value=httpx.Response(200, json={"data": {"id": 3, "enabled": False}}))
    assert client.update_serverless_worker(3, enabled=False) == {"id": 3, "enabled": False}
    assert route.calls.last.request.method == "PATCH"
    assert json.loads(route.calls.last.request.content) == {"enabled": False}

    client.update_serverless_worker(
        3, worker_id="w2", wake_url="https://w.example/2", tools=[], capabilities=["tools"],
        agents=["triage"])
    assert json.loads(route.calls.last.request.content) == {
        "worker_id": "w2", "wake_url": "https://w.example/2", "tools": [],
        "capabilities": ["tools"], "agents": ["triage"]}


@respx.mock
def test_delete_serverless_worker_accepts_204(client):
    route = respx.delete(f"{BASE_URL}/api/v2/serverless_workers/3").mock(
        return_value=httpx.Response(204))
    assert client.delete_serverless_worker(3) is None
    assert route.calls.last.request.method == "DELETE"


@respx.mock
def test_wake_serverless_worker_returns_data_on_202(client):
    route = respx.post(f"{BASE_URL}/api/v2/serverless_workers/3/wake").mock(
        return_value=httpx.Response(202, json={"data": {"worker_id": "w1", "status": "waking"}}))
    assert client.wake_serverless_worker(3) == {"worker_id": "w1", "status": "waking"}
    assert route.calls.last.request.method == "POST"
    assert route.calls.last.request.content == b""


# --- Run groups ---

GROUP = {"id": 5, "agent_id": 2, "name": "batch", "status": "open", "budget_usd": "10.5", "metadata": {}}


@respx.mock
def test_list_run_groups(client):
    route = respx.get(f"{BASE_URL}/api/v2/agents/pls/groups").mock(
        return_value=httpx.Response(200, json={"data": [GROUP]}))
    assert client.list_run_groups("pls") == [GROUP]
    assert route.calls.last.request.method == "GET"
    assert dict(route.calls.last.request.url.params) == {}
    client.list_run_groups("pls", status="closed")
    assert dict(route.calls.last.request.url.params) == {"status": "closed"}


@respx.mock
def test_create_run_group_sends_only_given_fields(client):
    route = respx.post(f"{BASE_URL}/api/v2/agents/2/groups").mock(
        return_value=httpx.Response(201, json={"data": GROUP}))
    assert client.create_run_group(2) == GROUP
    assert route.calls.last.request.method == "POST"
    assert json.loads(route.calls.last.request.content) == {}
    client.create_run_group(2, "batch", 10.5, {"k": "v"})
    assert json.loads(route.calls.last.request.content) == {
        "name": "batch", "budget_usd": 10.5, "metadata": {"k": "v"}}


@respx.mock
def test_create_run_group_raises_on_422(client):
    respx.post(f"{BASE_URL}/api/v2/agents/2/groups").mock(
        return_value=httpx.Response(422, json={"error": "budget_usd must be greater than 0"}))
    with pytest.raises(httpx.HTTPStatusError) as exc:
        client.create_run_group(2, budget_usd=0)
    assert exc.value.response.status_code == 422


@respx.mock
def test_get_run_group(client):
    detail = {**GROUP, "runs": {"completed": 2}, "spent_usd": "1.2000", "unpriced": 0}
    route = respx.get(f"{BASE_URL}/api/v2/agents/2/groups/5").mock(
        return_value=httpx.Response(200, json={"data": detail}))
    assert client.get_run_group(2, 5) == detail
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_get_run_group_raises_on_404(client):
    respx.get(f"{BASE_URL}/api/v2/agents/2/groups/9").mock(
        return_value=httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(httpx.HTTPStatusError) as exc:
        client.get_run_group(2, 9)
    assert exc.value.response.status_code == 404


@respx.mock
def test_update_run_group_sends_only_passed_keys(client):
    route = respx.patch(f"{BASE_URL}/api/v2/agents/2/groups/5").mock(
        return_value=httpx.Response(200, json={"data": GROUP}))
    assert client.update_run_group(2, 5, name="new") == GROUP
    assert route.calls.last.request.method == "PATCH"
    assert json.loads(route.calls.last.request.content) == {"name": "new"}
    client.update_run_group(2, 5, budget_usd=None)
    assert json.loads(route.calls.last.request.content) == {"budget_usd": None}
    client.update_run_group(2, 5, name=None, metadata={"a": 1})
    assert json.loads(route.calls.last.request.content) == {"name": None, "metadata": {"a": 1}}
    client.update_run_group(2, 5)
    assert json.loads(route.calls.last.request.content) == {}


@respx.mock
def test_list_run_group_runs(client):
    runs = [{"id": 11, "group_id": 5, "status": "running"}]
    route = respx.get(f"{BASE_URL}/api/v2/agents/2/groups/5/runs").mock(
        return_value=httpx.Response(200, json={"data": runs}))
    assert client.list_run_group_runs(2, 5) == runs
    assert route.calls.last.request.method == "GET"
    assert dict(route.calls.last.request.url.params) == {}
    client.list_run_group_runs(2, 5, status="running", limit=20)
    assert dict(route.calls.last.request.url.params) == {"status": "running", "limit": "20"}


@respx.mock
def test_close_run_group(client):
    closed = {**GROUP, "status": "closed"}
    route = respx.post(f"{BASE_URL}/api/v2/agents/2/groups/5/close").mock(
        return_value=httpx.Response(200, json={"data": closed}))
    assert client.close_run_group(2, 5) == closed
    assert route.calls.last.request.method == "POST"
    assert route.calls.last.request.content == b""


@respx.mock
def test_cancel_run_group(client):
    cancelled = {**GROUP, "status": "cancelled"}
    route = respx.post(f"{BASE_URL}/api/v2/agents/2/groups/5/cancel").mock(
        return_value=httpx.Response(200, json={"data": cancelled}))
    assert client.cancel_run_group(2, 5) == cancelled
    assert route.calls.last.request.method == "POST"
    assert route.calls.last.request.content == b""


@respx.mock
def test_rotate_key(client):
    key = {"name": "my key", "scope": {"kind": "api", "agents": "all"}, "inserted_at": "t", "token": "nrn_new"}
    route = respx.post(f"{BASE_URL}/api/v2/keys/my%20key/rotate").mock(
        return_value=httpx.Response(200, json={"data": key}))
    assert client.rotate_key("my key") == key
    assert route.calls.last.request.method == "POST"
    assert route.calls.last.request.content == b""


@respx.mock
def test_create_creator_key_returns_token(client):
    key = {"name": "ci", "scope": {"kind": "api", "agents": "created"}, "inserted_at": "t", "token": "nrn_x"}
    route = respx.post(f"{BASE_URL}/api/v2/creator_keys").mock(
        return_value=httpx.Response(201, json={"data": key}))
    assert client.create_creator_key("ci") == key
    assert route.calls.last.request.method == "POST"
    assert json.loads(route.calls.last.request.content) == {"name": "ci"}


@respx.mock
def test_list_creator_keys(client):
    route = respx.get(f"{BASE_URL}/api/v2/creator_keys").mock(
        return_value=httpx.Response(200, json={"data": [{"name": "ci"}]}))
    assert client.list_creator_keys() == [{"name": "ci"}]
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_delete_creator_key_by_name_returns_none(client):
    route = respx.delete(f"{BASE_URL}/api/v2/creator_keys/my%20key").mock(return_value=httpx.Response(204))
    assert client.delete_creator_key("my key") is None
    assert route.calls.last.request.method == "DELETE"


@respx.mock
def test_rotate_creator_key(client):
    key = {"name": "my key", "scope": {"kind": "api", "agents": "created"}, "inserted_at": "t", "token": "nrn_new"}
    route = respx.post(f"{BASE_URL}/api/v2/creator_keys/my%20key/rotate").mock(
        return_value=httpx.Response(200, json={"data": key}))
    assert client.rotate_creator_key("my key") == key
    assert route.calls.last.request.method == "POST"
    assert route.calls.last.request.content == b""


@respx.mock
def test_get_creator_key_with_spend(client):
    key = {"name": "my key", "scope": {"kind": "api", "agents": "created"}, "inserted_at": "t",
           "spend": {"hourly": {"spent_usd": "0.10", "resets_at": "t1"}}}
    route = respx.get(f"{BASE_URL}/api/v2/creator_keys/my%20key").mock(
        return_value=httpx.Response(200, json={"data": key}))
    assert client.get_creator_key("my key") == key
    assert route.calls.last.request.method == "GET"


@respx.mock
def test_get_creator_key_404_raises(client):
    respx.get(f"{BASE_URL}/api/v2/creator_keys/nope").mock(return_value=httpx.Response(404, json={}))
    with pytest.raises(httpx.HTTPStatusError):
        client.get_creator_key("nope")


@respx.mock
def test_set_creator_key_caps_sends_only_what_was_given(client):
    key = {"name": "my key", "spend": {}}
    route = respx.patch(f"{BASE_URL}/api/v2/creator_keys/my%20key").mock(
        return_value=httpx.Response(200, json={"data": key}))
    assert client.set_creator_key_caps("my key", daily_usd=5) == key
    assert route.calls.last.request.method == "PATCH"
    assert json.loads(route.calls.last.request.content) == {"spend_caps": {"daily_usd": "5"}}


@respx.mock
def test_set_creator_key_caps_none_sends_null(client):
    route = respx.patch(f"{BASE_URL}/api/v2/creator_keys/ci").mock(
        return_value=httpx.Response(200, json={"data": {}}))
    client.set_creator_key_caps("ci", hourly_usd=None, daily_usd="2.5")
    assert json.loads(route.calls.last.request.content) == {"spend_caps": {"hourly_usd": None, "daily_usd": "2.5"}}


@respx.mock
def test_set_creator_key_caps_no_caps_sends_empty_object(client):
    route = respx.patch(f"{BASE_URL}/api/v2/creator_keys/ci").mock(
        return_value=httpx.Response(200, json={"data": {}}))
    client.set_creator_key_caps("ci")
    assert json.loads(route.calls.last.request.content) == {"spend_caps": {}}


@respx.mock
def test_set_creator_key_caps_422_raises(client):
    respx.patch(f"{BASE_URL}/api/v2/creator_keys/ci").mock(return_value=httpx.Response(422, json={}))
    with pytest.raises(httpx.HTTPStatusError):
        client.set_creator_key_caps("ci", daily_usd=999)
