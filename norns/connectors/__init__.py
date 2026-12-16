"""Connectors: code that speaks one messaging service, served by a gateway.

A connection (a Slack workspace, a Telegram bot) is set up once in Norns
and shared by an account's Agents. A gateway is a worker that serves
connectors: Norns hands it each connection it should hold, with its config
and secrets, and the connector keeps the listener open, turns what it hears
into `Inbound` messages, and sends what Norns asks it to. It knows nothing
about runs: routing, replies and questions are Norns's.

    from norns import Norns
    from norns.connectors.slack import SlackConnector

    Norns(url, api_key=key).run_gateway([SlackConnector()])

Or serve connectors beside agents: `norns.run(agents, connectors=[...])`.

Writing one:

    class Discord(Connector):
        name = "discord"
        title = "Discord"
        secrets = ["bot_token"]

        async def listen(self, conn):
            ...                                  # runs until cancelled
            await conn.status("listening", identity="@bot in My Server")
            await conn.emit(Inbound(chat="123", text="hi", dm=True, ...))

        async def send(self, conn, out):
            ...                                  # post out.text to out.chat
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

__all__ = ["Connector", "Connection", "Inbound", "Outbound", "Sender"]


@dataclass
class Sender:
    id: str
    name: str | None = None


@dataclass
class Inbound:
    """One message a connection heard, in the shape Norns routes on.

    `id` is the service's message id: Norns drops a message it has seen, so
    a listener may hand the same one in twice. `thread` is the connector's
    choice of thread, and keys the conversation with `chat` unless the
    Agent's channel says otherwise."""

    chat: str
    text: str
    id: str | None = None
    chat_name: str | None = None
    thread: str | None = None
    dm: bool = False
    mentioned: bool = False
    sender: Sender | None = None

    def to_payload(self) -> dict:
        payload = {k: v for k, v in asdict(self).items() if v is not None}
        if self.sender is not None:
            payload["sender"] = {k: v for k, v in asdict(self.sender).items() if v is not None}
        return payload


@dataclass
class Outbound:
    """What Norns asks a connection to send: `kind` is "reply" (a run's
    output), "question" (a run waiting on ask_human; the next message in
    that chat answers it) or "failed" (a short apology for a run that
    broke). `address` is what the inbound message carried, so a connector
    can reply in its thread or to its message."""

    message_id: int
    kind: str
    text: str
    address: dict = field(default_factory=dict)
    run_id: int | None = None

    @property
    def chat(self) -> str | None:
        return self.address.get("chat")

    @property
    def thread(self) -> str | None:
        return self.address.get("thread")

    @property
    def dm(self) -> bool:
        return bool(self.address.get("dm"))

    @classmethod
    def from_payload(cls, payload: dict) -> "Outbound":
        return cls(
            message_id=payload["message_id"],
            kind=payload.get("kind") or "reply",
            text=payload.get("text") or "",
            address=payload.get("address") or {},
            run_id=payload.get("run_id"),
        )


class Connection:
    """One connection this gateway holds: its settings, and the way back
    to Norns."""

    def __init__(self, payload: dict, push: Callable[[str, dict], Awaitable[None]]):
        self.id: int = payload["id"]
        self.name: str = payload["name"]
        self.connector: str = payload["connector"]
        self.config: dict[str, Any] = payload.get("config") or {}
        self.secrets: dict[str, str] = payload.get("secrets") or {}
        self._push = push

    async def emit(self, message: Inbound) -> None:
        """Hand one heard message to Norns."""
        await self._push("connection_inbound", {"connection_id": self.id, "message": message.to_payload()})

    async def feedback(
        self,
        message: str,
        *,
        reaction: str | None = None,
        edited_text: str | None = None,
        sender: Sender | None = None,
        id: str | None = None,
    ) -> None:
        """Report a reaction to, or an edit of, one of the agent's messages.
        `message` is the id `send` returned for it. Norns records it as an
        outcome on the run that sent the message: approving reactions as
        `positive`, disapproving ones as `negative`, an edit as `edited`."""
        if reaction is not None:
            fb: dict[str, Any] = {"message": message, "kind": "reaction", "reaction": reaction}
        elif edited_text is not None:
            fb = {"message": message, "kind": "edit", "text": edited_text}
        else:
            raise ValueError("feedback needs a reaction or edited_text")
        if sender is not None:
            fb["sender"] = {k: v for k, v in asdict(sender).items() if v is not None}
        if id is not None:
            fb["id"] = id
        await self._push("connection_feedback", {"connection_id": self.id, "feedback": fb})

    async def status(self, status: str, *, detail: str | None = None, identity: str | None = None) -> None:
        """Report the listener's state: "listening" or "error"."""
        payload: dict[str, Any] = {"connection_id": self.id, "status": status}
        if detail is not None:
            payload["detail"] = detail
        if identity is not None:
            payload["identity"] = identity
        await self._push("connection_status", payload)

    def __repr__(self) -> str:
        return f"<Connection {self.name} ({self.connector})>"


class Connector:
    """Subclass and set `name`; implement `listen` and `send`.

    `title`, `summary`, `needs`, `secrets` and `config` describe it in the
    Connections directory (`secrets` and `config` are field names). A
    first-party connector already listed there needs only `name`."""

    name: str = ""
    title: str | None = None
    summary: str | None = None
    needs: str | None = None
    secrets: list[str] = []
    config: list[str] = []
    listens: str = "socket"

    async def listen(self, conn: Connection) -> None:
        """Hold the listener open until cancelled. Report status, emit
        messages. An exception is reported as an error and the listener is
        restarted after a pause."""
        raise NotImplementedError

    async def send(self, conn: Connection, out: Outbound) -> str | None:
        """Send one message. Raise to report it failed. Return the service's
        id for the posted message, if it has one, so feedback on it
        (`Connection.feedback`) reaches the run that sent it."""
        raise NotImplementedError

    def declaration(self) -> dict:
        decl: dict[str, Any] = {"name": self.name}
        for key in ("title", "summary", "needs"):
            if getattr(self, key):
                decl[key] = getattr(self, key)
        if self.secrets:
            decl["secrets"] = list(self.secrets)
        if self.config:
            decl["config"] = list(self.config)
        decl["listens"] = self.listens
        return decl
