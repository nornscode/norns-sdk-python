"""Tests for agent definition and tool decorator."""

import pytest

from norns import Agent, in_pack, tool


def test_tool_decorator_basic():
    @tool
    def search(query: str) -> str:
        """Search the web."""
        return f"results for {query}"

    assert search.name == "search"
    assert search.description == "Search the web."
    assert search.side_effect is False
    assert search.input_schema["properties"]["query"]["type"] == "string"
    assert search.input_schema["required"] == ["query"]


def test_tool_decorator_with_options():
    @tool(name="send_email", side_effect=True)
    def email(to: str, subject: str, body: str) -> str:
        """Send an email."""
        return "sent"

    assert email.name == "send_email"
    assert email.side_effect is True
    assert set(email.input_schema["required"]) == {"to", "subject", "body"}


def test_tool_decorator_optional_params():
    @tool
    def greet(name: str, greeting: str = "Hello") -> str:
        return f"{greeting}, {name}!"

    assert greet.input_schema["required"] == ["name"]
    assert "greeting" in greet.input_schema["properties"]


def test_tool_type_inference():
    @tool
    def mixed(text: str, count: int, ratio: float, flag: bool) -> str:
        return "ok"

    props = mixed.input_schema["properties"]
    assert props["text"]["type"] == "string"
    assert props["count"]["type"] == "integer"
    assert props["ratio"]["type"] == "number"
    assert props["flag"]["type"] == "boolean"


def test_tool_handler_callable():
    @tool
    def echo(msg: str) -> str:
        return msg

    result = echo.handler(msg="hello")
    assert result == "hello"


def test_tool_registration_format():
    @tool(side_effect=True)
    def dangerous(target: str) -> str:
        """Do something risky."""
        return "done"

    reg = dangerous.to_registration()
    assert reg["name"] == "dangerous"
    assert reg["description"] == "Do something risky."
    assert reg["side_effect"] is True
    assert "input_schema" in reg


def test_agent_defaults():
    agent = Agent(name="test")
    assert agent.model == "claude-sonnet-5"
    assert agent.mode is None
    assert agent.on_failure == "retry_last_step"
    assert agent.max_steps == 50
    assert agent.tools == []


def test_agent_with_tools():
    @tool
    def search(query: str) -> str:
        """Search."""
        return ""

    agent = Agent(name="bot", tools=[search])
    assert len(agent.tools) == 1


def test_agent_registration_format():
    @tool
    def search(query: str) -> str:
        """Search."""
        return ""

    agent = Agent(
        name="bot",
        model="claude-haiku-4-5-20251001",
        system_prompt="You are helpful.",
        tools=[search],
    )

    reg = agent.to_registration()
    assert reg["name"] == "bot"
    assert reg["model"] == "claude-haiku-4-5-20251001"
    assert reg["system_prompt"] == "You are helpful."
    assert "mode" not in reg
    assert reg["tools"] == ["search"]


def test_mode_is_deprecated_and_not_sent():
    with pytest.warns(DeprecationWarning, match="mode is deprecated"):
        agent = Agent(name="bot", mode="conversation")

    assert "mode" not in agent.to_registration()


def test_agent_policy_fields_default_to_unset():
    agent = Agent(name="test")
    assert agent.allowed_tools is None
    assert agent.subagents is None
    assert agent.subagent_conversation is None


def test_allowed_tools_must_name_the_agents_tools():
    @tool
    def search(query: str) -> str:
        """Search."""
        return ""

    Agent(name="bot", tools=[search], allowed_tools=["search"])
    with pytest.raises(ValueError, match="send_email"):
        Agent(name="bot", tools=[search], allowed_tools=["search", "send_email"])
    with pytest.raises(ValueError, match="built-ins"):
        Agent(name="bot", tools=[search], allowed_tools=["ask_human"])


def test_subagent_conversation_is_validated():
    for value in ("per_launch", "per_parent"):
        assert Agent(name="bot", subagent_conversation=value).subagent_conversation == value
    with pytest.raises(ValueError, match="per_parent"):
        Agent(name="bot", subagent_conversation="shared")


def test_tool_pack_is_sent_only_when_set():
    @tool(pack="coding")
    def open_pull_request(repo: str) -> str:
        """Open a PR."""
        return "ok"

    @tool
    def plain(x: str) -> str:
        """Plain."""
        return x

    assert open_pull_request.to_registration()["pack"] == "coding"
    assert "pack" not in plain.to_registration()


def test_tool_pack_name_is_validated():
    with pytest.raises(ValueError, match="pack must be"):
        @tool(pack="Coding Tools")
        def bad(x: str) -> str:
            """Bad."""
            return x


def test_in_pack_tags_copies():
    @tool
    def a(x: str) -> str:
        """A."""
        return x

    @tool
    def b(x: str) -> str:
        """B."""
        return x

    packed = in_pack("coding", [a, b])
    assert [t.pack for t in packed] == ["coding", "coding"]
    assert a.pack is None


def test_packs_become_an_allowlist_policy():
    from norns.client import agent_body

    body = agent_body(Agent(name="coder", packs=["coding"]))
    assert body["model_config"]["tools"] == {"mode": "allowlist", "allowed_tools": [], "packs": ["coding"]}

    @tool
    def search(q: str) -> str:
        """Search."""
        return q

    body = agent_body(Agent(name="both", tools=[search], allowed_tools=["search"], packs=["coding"]))
    assert body["model_config"]["tools"] == {"mode": "allowlist", "allowed_tools": ["search"], "packs": ["coding"]}

    assert "tools" not in agent_body(Agent(name="open"))["model_config"]


def test_input_policy_goes_in_model_config_only_when_set():
    from norns.client import agent_body

    body = agent_body(Agent(name="chat", input_policy="steer", debounce_ms=1000))
    assert body["model_config"]["input_policy"] == "steer"
    assert body["model_config"]["debounce_ms"] == 1000

    plain = agent_body(Agent(name="plain"))["model_config"]
    assert "input_policy" not in plain and "debounce_ms" not in plain

    with pytest.raises(ValueError, match="input_policy"):
        Agent(name="typo", input_policy="steering")


def test_builtins_go_in_the_tools_policy_without_making_an_allowlist():
    from norns.client import agent_body

    body = agent_body(Agent(name="public", builtins=["ask_human"]))
    assert body["model_config"]["tools"] == {"builtins": ["ask_human"]}

    body = agent_body(Agent(name="quiet", builtins=[]))
    assert body["model_config"]["tools"] == {"builtins": []}

    body = agent_body(Agent(name="coder", packs=["coding"], builtins=["wait"]))
    assert body["model_config"]["tools"] == {"mode": "allowlist", "allowed_tools": [], "packs": ["coding"], "builtins": ["wait"]}

    assert "tools" not in agent_body(Agent(name="default"))["model_config"]
