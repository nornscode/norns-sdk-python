"""Tools loaded on demand: the policy fields an Agent sends."""

from norns import Agent
from norns.client import agent_body


def test_load_tools_and_always_loaded_go_in_model_config():
    body = agent_body(
        Agent(name="manager", packs=["mail"], load_tools="on_demand", always_loaded=["now", "messaging"])
    )
    tools = body["model_config"]["tools"]
    assert tools["load"] == "on_demand"
    assert tools["always_loaded"] == ["now", "messaging"]
    assert tools["packs"] == ["mail"]


def test_left_out_by_default():
    assert "tools" not in agent_body(Agent(name="plain"))["model_config"]
