"""ToolWorker (tools only) and per-pack settings on tool tasks."""

import asyncio
from unittest.mock import patch

import pytest

from norns import (
    Agent,
    ToolWorker,
    current_agent_id,
    current_idempotency_key,
    current_subagent_id,
    in_pack,
    tool,
    tool_settings,
)
from norns.client import agent_body


@tool
def github_prs(repo: str) -> str:
    """List open PRs."""
    return repo


def test_settings_go_in_model_config():
    body = agent_body(Agent(name="group-a", packs=["github"], settings={"github": {"repos": ["acme/web"]}}))
    assert body["model_config"]["tools"]["settings"] == {"github": {"repos": ["acme/web"]}}
    assert "tools" not in agent_body(Agent(name="plain"))["model_config"]


def test_settings_must_map_packs_to_dicts():
    with pytest.raises(ValueError, match="settings must map pack names"):
        Agent(name="bad", settings={"github": ["acme/web"]})


def test_a_tool_reads_its_settings_and_the_serving_agent():
    seen = []

    @tool(side_effect=True)
    def file_issue(title: str) -> str:
        """File an issue."""
        seen.append((tool_settings(), current_agent_id(), current_subagent_id(), current_idempotency_key()))
        return "ok"

    task = {
        "tool_name": "file_issue",
        "input": {"title": "x"},
        "run_id": 7,
        "agent_id": 3,
        "subagent_id": 91,
        "idempotency_key": "k1",
        "settings": {"repos": ["acme/web"]},
    }
    result = asyncio.run(ToolWorker("https://norns.example.com")._handle_tool_task(task, {"file_issue": file_issue}))

    assert result["status"] == "ok"
    assert seen == [({"repos": ["acme/web"]}, 3, 91, "k1")]
    # Outside a tool call, and for a server that sends none.
    assert tool_settings() == {} and current_agent_id() is None

    seen.clear()
    asyncio.run(ToolWorker("https://norns.example.com")._handle_tool_task({"tool_name": "file_issue", "input": {"title": "y"}}, {"file_issue": file_issue}))
    assert seen == [({}, None, None, None)]


def test_joins_with_tools_only_and_no_agent():
    worker = ToolWorker("https://norns.example.com", api_key="nrn_test")
    worker._serve_agents = "all"
    payload = worker._join_payload([Agent(name="tools", tools=in_pack("github", [github_prs]))], "norns-tools")

    assert payload["capabilities"] == ["tools"]
    assert payload["agents"] == "all"
    assert payload["tools"] == [
        {"name": "github_prs", "description": "List open PRs.", "input_schema": payload["tools"][0]["input_schema"],
         "side_effect": False, "pack": "github"}
    ]


def test_run_pushes_no_definition_and_serves_the_tools():
    worker = ToolWorker("https://norns.example.com", api_key="nrn_test")
    calls = {}

    async def fake_loop(agents, worker_id):
        calls["agents"] = agents
        calls["worker_id"] = worker_id
        calls["capabilities"] = worker._capabilities
        calls["serve"] = worker._serve_agents

    with patch("httpx.Client") as http, patch.object(worker, "_run_loop", fake_loop):
        worker.run(in_pack("github", [github_prs]), worker_id="norns-tools", serve_agents="shared")

    http.assert_not_called()
    assert [t.name for a in calls["agents"] for t in a.tools] == ["github_prs"]
    assert calls["worker_id"] == "norns-tools"
    assert calls["capabilities"] == ["tools"]
    assert calls["serve"] == "shared"


def test_a_shared_worker_can_serve_model_calls_too():
    worker = ToolWorker("https://norns.example.com", api_key="nrn_test")

    async def fake_loop(agents, worker_id):
        return None

    with patch.object(worker, "_run_loop", fake_loop):
        worker.run([github_prs], capabilities=["llm", "tools"], serve_agents="shared")

    assert worker._capabilities == ["llm", "tools"]


def test_on_join_runs_after_a_join():
    joined = []
    worker = ToolWorker("https://norns.example.com", on_join=lambda: joined.append(True))
    worker._check_join_reply([None, "1", "worker:lobby", "phx_reply", {"status": "ok", "response": {}}])

    import time

    deadline = time.time() + 2
    while not joined and time.time() < deadline:
        time.sleep(0.01)
    assert joined == [True]


def test_rejects_things_that_are_not_tools():
    with pytest.raises(TypeError):
        ToolWorker("https://norns.example.com").run(["github_prs"])
