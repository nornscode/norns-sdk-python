"""Gateways: a worker that serves connectors holds the connections Norns
hands it, emits what they hear, and sends what Norns asks it to."""

import asyncio

import pytest
import json

from norns import Norns
from norns.client import websockets  # patched below
from norns.connectors import Connector, Inbound, Sender
from norns.connectors.slack import SlackConnector, _SlackState, to_mrkdwn

from tests.fakes import FakeWS


class Echo(Connector):
    name = "echo"
    title = "Echo"
    secrets = ["token"]

    def __init__(self):
        self.listening = asyncio.Event()
        self.sent = []
        self.conn = None

    async def listen(self, conn):
        self.conn = conn
        await conn.status("listening", identity="@echo")
        self.listening.set()
        await asyncio.Event().wait()

    async def send(self, conn, out):
        if out.text == "boom":
            raise RuntimeError("service said no")
        self.sent.append((conn.secrets["token"], out.chat, out.thread, out.text, out.kind))
        return f"{out.chat}:posted-{out.message_id}"


def frame(event, payload):
    return json.dumps([None, None, "worker:lobby", event, payload])


async def wait_until(pred, timeout=2):
    for _ in range(int(timeout / 0.01)):
        if pred():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met in time")


def pushed(fake, event):
    return [m[4] for m in fake.sent if m[3] == event]


def test_gateway_joins_with_connectors_and_holds_what_it_is_handed(monkeypatch):
    echo = Echo()
    norns = Norns("http://localhost:4000", api_key="nrn_test")
    norns._connectors = [echo]
    norns._serve_agents = "all"
    norns._capabilities = ["tools"]
    fake = FakeWS()
    monkeypatch.setattr(websockets, "connect", lambda url: fake)

    async def scenario():
        run = asyncio.create_task(norns._run_loop([], "gw-1"))
        await wait_until(lambda: "phx_join" in fake.events())
        join = fake.sent[0][4]
        assert join["connectors"] == [{"name": "echo", "title": "Echo", "secrets": ["token"], "listens": "socket"}]
        assert join["agents"] == "all" and join["tools"] == []

        fake.incoming.put_nowait(frame("connection_start", {"id": 7, "name": "e", "connector": "echo", "config": {}, "secrets": {"token": "s3"}}))
        await asyncio.wait_for(echo.listening.wait(), 2)
        assert pushed(fake, "connection_status") == [{"connection_id": 7, "status": "listening", "identity": "@echo"}]

        await echo.conn.emit(Inbound(chat="C1", text="hi", id="m1", dm=True, sender=Sender(id="U1", name="Ann")))
        assert pushed(fake, "connection_inbound") == [
            {"connection_id": 7, "message": {"chat": "C1", "text": "hi", "id": "m1", "dm": True, "mentioned": False, "sender": {"id": "U1", "name": "Ann"}}}
        ]

        fake.incoming.put_nowait(frame("connection_deliver", {"message_id": 3, "connection_id": 7, "kind": "reply", "text": "hello", "address": {"chat": "C1", "thread": "t1"}}))
        fake.incoming.put_nowait(frame("connection_deliver", {"message_id": 4, "connection_id": 7, "kind": "reply", "text": "boom", "address": {"chat": "C1"}}))
        fake.incoming.put_nowait(frame("connection_deliver", {"message_id": 5, "connection_id": 99, "kind": "reply", "text": "x", "address": {}}))
        await wait_until(lambda: len(pushed(fake, "connection_sent")) == 3)

        assert echo.sent == [("s3", "C1", "t1", "hello", "reply")]
        sent = {p["message_id"]: p for p in pushed(fake, "connection_sent")}
        assert sent[3]["ok"] is True and sent[3]["external_id"] == "C1:posted-3"
        assert sent[4]["ok"] is False and "service said no" in sent[4]["detail"]
        assert sent[5]["ok"] is False

        fake.incoming.put_nowait(frame("connection_stop", {"connection_id": 7}))
        await wait_until(lambda: 7 not in norns_gateway_connections())

        norns.shutdown()
        await asyncio.wait_for(run, 3)

    gateways = []
    orig = __import__("norns.connectors.gateway", fromlist=["Gateway"]).Gateway

    class Spy(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            gateways.append(self)

    monkeypatch.setattr("norns.client.Gateway", Spy)

    def norns_gateway_connections():
        return gateways[0].connections if gateways else {}

    asyncio.run(asyncio.wait_for(scenario(), 10))


def test_a_failing_listener_reports_an_error_and_restarts(monkeypatch):
    from norns.connectors.gateway import Gateway

    calls = []

    class Flaky(Connector):
        name = "flaky"

        async def listen(self, conn):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("socket refused")
            await asyncio.Event().wait()

    async def scenario():
        sent = []

        async def push(event, payload):
            sent.append((event, payload))

        gw = Gateway([Flaky()], push)
        monkeypatch.setattr("norns.connectors.gateway.asyncio.sleep", _fast_sleep)
        gw.start({"id": 1, "name": "f", "connector": "flaky"})
        await wait_until(lambda: len(calls) == 2)
        assert ("connection_status", {"connection_id": 1, "status": "error", "detail": "socket refused"}) in sent
        gw.stop_all()

    asyncio.run(scenario())


_real_sleep = asyncio.sleep


async def _fast_sleep(_seconds):
    await _real_sleep(0)


# -- Slack -----------------------------------------------------------------


class FakeWeb:
    def __init__(self, thread_users=()):
        self.posted = []
        self.reactions = []
        self.thread_users = list(thread_users)

    async def users_info(self, user):
        return {"user": {"name": user.lower(), "profile": {"display_name": {"U1": "Anson", "U2": "Benji"}.get(user, "")}}}

    async def conversations_info(self, channel):
        return {"channel": {"name": "eng"}}

    async def conversations_replies(self, channel, ts, limit):
        return {"messages": [{"user": u} for u in self.thread_users]}

    async def chat_postMessage(self, **kwargs):
        self.posted.append(kwargs)
        return {"ok": True, "ts": "9.9"}

    async def reactions_add(self, **kwargs):
        self.reactions.append(("add", kwargs["timestamp"]))

    async def reactions_remove(self, **kwargs):
        self.reactions.append(("remove", kwargs["timestamp"]))


class Conn:
    id = 1
    name = "s"
    config = {}


def slack_inbound(event, web=None, config=None):
    conn = Conn()
    conn.config = config or {}
    state = _SlackState(web or FakeWeb(), bot_user_id="UBOT")
    return asyncio.run(SlackConnector().to_inbound(conn, state, event))


def test_slack_dm_is_one_conversation_with_no_thread():
    msg = slack_inbound({"type": "message", "channel": "D1", "channel_type": "im", "user": "U1", "ts": "1.1", "text": "hi"})
    assert msg.dm and msg.thread is None and msg.id == "D1:1.1"
    assert msg.sender.name == "Anson" and msg.chat_name is None


def test_slack_mention_in_a_channel_threads_under_itself_and_strips_the_bot():
    msg = slack_inbound({"type": "app_mention", "channel": "C1", "user": "U1", "ts": "2.2", "text": "<@UBOT> ask <@U2> about it"})
    assert msg.mentioned and not msg.dm
    assert msg.thread == "2.2" and msg.chat_name == "#eng"
    assert msg.text == "ask @Benji about it"


def test_slack_skips_bots_edits_and_unaddressed_chatter():
    assert slack_inbound({"type": "message", "channel": "C1", "bot_id": "B1", "ts": "1", "text": "x"}) is None
    assert slack_inbound({"type": "message", "subtype": "message_changed", "channel": "C1", "ts": "1"}) is None
    assert slack_inbound({"type": "message", "channel": "C1", "user": "U1", "ts": "3", "text": "lunch?"}) is None
    assert slack_inbound({"type": "message", "channel": "C1", "user": "U1", "ts": "3", "text": "lunch?"}, config={"all_messages": True}) is not None


def test_slack_reply_in_a_thread_the_bot_spoke_in_counts_as_addressed():
    web = FakeWeb(thread_users=["U1", "UBOT"])
    msg = slack_inbound({"type": "message", "channel": "C1", "user": "U1", "ts": "5", "thread_ts": "4", "text": "and the other one?"}, web)
    assert msg.mentioned and msg.thread == "4"


def test_slack_send_replies_in_thread_as_mrkdwn_and_clears_the_reaction():
    from norns.connectors import Outbound

    connector = SlackConnector()
    web = FakeWeb()
    connector._state[1] = _SlackState(web, bot_user_id="UBOT")
    out = Outbound(message_id=1, kind="reply", text="**Done.** See [PR](https://x.test/1)", address={"chat": "C1", "thread": "2.2", "id": "C1:2.2"})

    assert asyncio.run(connector.send(Conn(), out)) == "C1:9.9"
    assert web.posted == [{"channel": "C1", "text": "*Done.* See <https://x.test/1|PR>", "thread_ts": "2.2"}]
    assert web.reactions == [("remove", "2.2")]


def test_slack_reaction_on_the_bots_message_is_reported_as_feedback():
    pushes = []

    async def push(event, payload):
        pushes.append((event, payload))

    from norns.connectors import Connection

    conn = Connection({"id": 1, "name": "s", "connector": "slack"}, push)
    state = _SlackState(FakeWeb(), bot_user_id="UBOT")
    connector = SlackConnector()

    def react(**event):
        asyncio.run(connector.on_reaction(conn, state, {"type": "reaction_added", **event}))

    react(user="U1", reaction="-1", item_user="UBOT", item={"type": "message", "channel": "C1", "ts": "9.9"})
    react(user="UBOT", reaction="thinking_face", item_user="U1", item={"type": "message", "channel": "C1", "ts": "1.1"})
    react(user="U1", reaction="+1", item_user="U2", item={"type": "message", "channel": "C1", "ts": "1.2"})
    react(user="U1", reaction="+1", item={"type": "file", "file": "F1"})

    assert pushes == [
        ("connection_feedback", {"connection_id": 1, "feedback": {"message": "C1:9.9", "kind": "reaction", "reaction": "-1", "sender": {"id": "U1", "name": "Anson"}}})
    ]


def test_connection_feedback_needs_a_reaction_or_an_edit():
    from norns.connectors import Connection

    pushes = []

    async def push(event, payload):
        pushes.append(payload)

    conn = Connection({"id": 2, "name": "x", "connector": "x"}, push)
    asyncio.run(conn.feedback("m1", edited_text="final", id="e1"))
    assert pushes == [{"connection_id": 2, "feedback": {"message": "m1", "kind": "edit", "text": "final", "id": "e1"}}]
    with pytest.raises(ValueError):
        asyncio.run(conn.feedback("m1"))


def test_to_mrkdwn_bullets_and_headings():
    assert to_mrkdwn("# Plan\n- one\n- two") == "*Plan*\n• one\n• two"


def test_definition_takes_channels_that_name_a_connection():
    from norns import Agent
    from norns.client import definition_body

    body = definition_body(
        [Agent(name="mimir-agent", system_prompt="p")],
        [{"name": "slack", "connection": "deeptree-slack", "subagent": "mimir-agent", "match": {"mention": True}}],
    )
    assert body["channels"] == [{"name": "slack", "connection": "deeptree-slack", "subagent": "mimir-agent", "match": {"mention": True}}]
    assert definition_body([Agent(name="a", system_prompt="p")], {"web": ["a"]})["channels"] == [{"name": "web", "to": ["a"]}]
