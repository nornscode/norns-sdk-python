"""Code mode (norns.code): run_code programs replay against the journal Norns sends."""

import asyncio
import json

import pytest

pytest.importorskip("pydantic_monty")

from norns import Agent, ToolWorker, code_tool  # noqa: E402
from norns.client import agent_body  # noqa: E402
from norns.code import Paused, run_program  # noqa: E402

FUNCTIONS = [
    {
        "name": "mail_search",
        "pack": "mail",
        "description": "Search the inbox.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
    },
    {
        "name": "mail_read",
        "pack": "mail",
        "description": "Read one message.",
        "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
    },
]


def fake_tool(name, args):
    if name == "mail_search":
        return False, json.dumps([{"id": "a"}, {"id": "b"}])
    if args.get("id") == "bad":
        return True, "no such message"
    return False, f"body of {args['id']}"


def drive(code, functions=FUNCTIONS, limits=None):
    """What Norns does: run each call the program pauses at, send it back."""
    journal = []
    for _ in range(40):
        result = run_program(code=code, functions=functions, journal=journal, limits=limits)
        if not isinstance(result, Paused):
            return result, journal
        assert len(result.calls) == 1
        for call in result.calls:
            is_error, content = fake_tool(call["name"], call["arguments"])
            journal.append({**call, "result": content, "is_error": is_error})
    raise AssertionError("program never finished")


def test_calls_pause_one_at_a_time_and_replay_to_the_end():
    code = 'hits = mail_search(query="invoices")\n[mail_read(id=h["id"]) for h in hits]'

    first = run_program(code=code, functions=FUNCTIONS, journal=[])
    assert first == Paused(calls=[{"seq": 1, "name": "mail_search", "arguments": {"query": "invoices"}}])

    out, journal = drive(code)
    assert [e["seq"] for e in journal] == [1, 2, 3]
    assert out.startswith('[\n  "body of a",\n  "body of b"\n]')
    assert '1. mail_search(query="invoices") -> ok' in out


def test_awaited_calls_work_too():
    out, journal = drive('x = await mail_search(query="q")\nawait mail_read(id=x[0]["id"])')
    assert out.startswith("body of a")
    assert len(journal) == 2


def test_a_tool_error_is_a_runtime_error_the_program_can_catch():
    out, _ = drive('try:\n    mail_read(id="bad")\nexcept RuntimeError as e:\n    r = str(e)\nr')
    assert out.startswith("mail_read failed: no such message")


def test_an_uncaught_error_fails_with_the_calls_made():
    with pytest.raises(RuntimeError) as e:
        drive('mail_search(query="q")\nmail_read(id="bad")')
    text = str(e.value)
    assert text.startswith("The program failed:")
    assert "RuntimeError: mail_read failed: no such message" in text
    assert '1. mail_search(query="q") -> ok' in text


def test_syntax_errors_and_unknown_functions_come_back_to_the_model():
    with pytest.raises(RuntimeError, match="SyntaxError"):
        run_program(code="def (", functions=FUNCTIONS, journal=[])
    with pytest.raises(RuntimeError, match="name 'send_email' is not defined"):
        run_program(code='send_email(to="x")', functions=FUNCTIONS, journal=[])


def test_arguments_are_checked_and_positional_ones_mapped():
    assert run_program(code='mail_search("q", 5)', functions=FUNCTIONS, journal=[]).calls[0]["arguments"] == {
        "query": "q",
        "limit": 5,
    }
    with pytest.raises(RuntimeError, match="missing required argument"):
        run_program(code="mail_search()", functions=FUNCTIONS, journal=[])


def test_a_program_that_changes_on_replay_is_refused():
    journal = [{"seq": 1, "name": "mail_search", "arguments": {"query": "other"}, "result": "[]", "is_error": False}]
    with pytest.raises(RuntimeError, match="not deterministic"):
        run_program(code='mail_search(query="q")', functions=FUNCTIONS, journal=journal)


def test_the_call_limit_holds():
    with pytest.raises(RuntimeError, match="more than 3 tool calls"):
        drive('for i in range(10):\n    mail_read(id=str(i))', limits={"max_calls": 3})


def test_describe_and_print_are_answered_here():
    out, journal = drive('print(describe("mail"))\n"done"')
    assert journal == []
    assert out.startswith("done")
    assert "mail_search(query, limit=None)" in out


def test_no_files_or_network():
    with pytest.raises(RuntimeError, match="PermissionError"):
        run_program(code='import os\nos.listdir("/")', functions=FUNCTIONS, journal=[])


def test_the_worker_answers_paused_and_never_remembers_it():
    worker = ToolWorker("https://norns.example.com")
    task = {
        "tool_name": "run_code",
        "input": {"code": 'mail_search(query="q")', "functions": FUNCTIONS, "journal": []},
        "idempotency_key": "k",
    }
    result = asyncio.run(worker._handle_tool_task(task, {"run_code": code_tool()}))
    assert result == {"status": "paused", "calls": [{"seq": 1, "name": "mail_search", "arguments": {"query": "q"}}]}
    assert "k" not in worker._completed


def test_code_tool_registers_in_the_code_pack():
    reg = code_tool().to_registration()
    assert reg["name"] == "run_code"
    assert reg["pack"] == "code"


def test_agent_code_and_load_tools_code_go_in_model_config():
    assert agent_body(Agent(name="a", code=True))["model_config"]["tools"] == {"code": True}
    assert agent_body(Agent(name="b", load_tools="code"))["model_config"]["tools"] == {"load": "code"}
    assert "tools" not in agent_body(Agent(name="c"))["model_config"]
