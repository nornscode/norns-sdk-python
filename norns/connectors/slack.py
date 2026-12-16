"""Slack, through a Slack app in Socket Mode.

Install with `pip install norns-sdk[slack]`. The connection's secrets are
the app's bot token (`bot_token`, xoxb-) and an app-level token with
`connections:write` (`app_token`, xapp-). Subscribe the app to the
`message.im`, `message.channels` (and `message.groups` for private
channels) and `app_mention` bot events, and to `reaction_added` (scope
`reactions:read`) for feedback.

What it hands Norns:

  * A DM to the bot: `dm`, no thread, so a DM is one conversation.
  * A channel message that mentions the bot, or replies in a thread the bot
    already spoke in (`mentioned`): threaded under itself (or the thread it
    is in), so each thread is a conversation. Other channel messages are
    not handed in unless the connection's config has `all_messages: true`.
  * The bot's own mention is stripped; other mentions become `@Name`.
  * Bot messages and edits are skipped.

Replies go to the message's thread, with Markdown turned into Slack's
mrkdwn. While a run is working on a message, it carries a :thinking_face:
reaction.

A reaction someone puts on one of the bot's replies is reported as
feedback, which Norns records as an outcome on the run that sent it
(:+1: positive, :-1: negative, anything else as a reaction).

Subclass and override `transform` to change what reaches the agent (add a
project tag, expand links).
"""

from __future__ import annotations

import asyncio
import logging
import re

from norns.connectors import Connection, Connector, Inbound, Outbound, Sender

logger = logging.getLogger("norns.connectors.slack")

THINKING = "thinking_face"


def to_mrkdwn(text: str) -> str:
    """Common Markdown to Slack mrkdwn: links, headings, bold, bullets."""
    if not text:
        return text
    out = re.sub(r"\[([^\]]+)\]\((https?://[^\)]+)\)", r"<\2|\1>", text)
    out = re.sub(r"(?m)^\s*#{1,6}\s+(.+)$", r"*\1*", out)
    out = re.sub(r"\*\*(.+?)\*\*", r"*\1*", out)
    out = re.sub(r"__(.+?)__", r"*\1*", out)
    out = re.sub(r"(?m)^(\s*)[-*]\s+", r"\1• ", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


class SlackConnector(Connector):
    name = "slack"
    title = "Slack"
    secrets = ["bot_token", "app_token"]
    listens = "socket"

    def __init__(self):
        self._state: dict[int, _SlackState] = {}

    # -- listening ------------------------------------------------------------

    async def listen(self, conn: Connection) -> None:
        try:
            from slack_sdk.socket_mode.aiohttp import SocketModeClient
            from slack_sdk.socket_mode.response import SocketModeResponse
            from slack_sdk.web.async_client import AsyncWebClient
        except ImportError as e:  # pragma: no cover - depends on extras
            raise RuntimeError("SlackConnector needs `pip install norns-sdk[slack]`") from e

        bot_token = conn.secrets.get("bot_token")
        app_token = conn.secrets.get("app_token")
        if not bot_token or not app_token:
            await conn.status("error", detail="needs bot_token and app_token")
            await asyncio.Event().wait()  # until the secrets change and Norns restarts us

        web = AsyncWebClient(token=bot_token)
        auth = await web.auth_test()
        state = _SlackState(web, bot_user_id=auth["user_id"])
        self._state[conn.id] = state

        client = SocketModeClient(app_token=app_token, web_client=web)

        async def on_request(sm_client, req):
            await sm_client.send_socket_mode_response(SocketModeResponse(envelope_id=req.envelope_id))
            if req.type != "events_api":
                return
            event = (req.payload or {}).get("event") or {}
            if event.get("type") == "reaction_added":
                try:
                    await self.on_reaction(conn, state, event)
                except Exception as e:
                    logger.warning(f"{conn.name}: could not report a Slack reaction: {e}")
                return
            try:
                inbound = await self.to_inbound(conn, state, event)
                if inbound is not None:
                    inbound = await self.transform(conn, event, inbound)
                if inbound is not None:
                    await conn.emit(inbound)
                    if inbound.dm or inbound.mentioned:
                        await state.thinking(inbound.chat, inbound.id, True)
            except Exception as e:
                logger.warning(f"{conn.name}: could not hand in a Slack event: {e}")

        client.socket_mode_request_listeners.append(on_request)
        await client.connect()
        await conn.status("listening", identity=f"@{auth.get('user')} in {auth.get('team')}")
        try:
            await asyncio.Event().wait()
        finally:
            self._state.pop(conn.id, None)
            await client.close()

    async def to_inbound(self, conn: Connection, state: "_SlackState", event: dict) -> Inbound | None:
        """One Slack event as an Inbound, or None to skip it."""
        if event.get("type") not in ("message", "app_mention"):
            return None
        if event.get("bot_id") or event.get("subtype"):
            return None
        channel, ts = event.get("channel"), event.get("ts")
        if not channel or not ts:
            return None

        text = event.get("text") or ""
        mine = f"<@{state.bot_user_id}>"
        dm = event.get("channel_type") == "im" or channel.startswith("D")
        mentioned = mine in text
        thread = None if dm else (event.get("thread_ts") or ts)

        # A reply in a thread the bot already spoke in is addressed to it.
        if not dm and not mentioned and event.get("thread_ts"):
            mentioned = await state.spoke_in_thread(channel, event["thread_ts"])

        # Unaddressed channel chatter stays out of Norns unless the
        # connection's config asks for it (`all_messages: true`).
        if not dm and not mentioned and not conn.config.get("all_messages"):
            return None

        text = await state.resolve_mentions(text.replace(mine, "").strip())
        user = event.get("user")

        return Inbound(
            id=f"{channel}:{ts}",
            chat=channel,
            chat_name=None if dm else await state.channel_name(channel),
            thread=thread,
            dm=dm,
            mentioned=mentioned,
            sender=Sender(id=user, name=await state.user_name(user)) if user else None,
            text=text,
        )

    async def on_reaction(self, conn: Connection, state: "_SlackState", event: dict) -> None:
        """A reaction on a message: feedback if the message is one of ours.
        Norns ignores reactions to messages it didn't send, so this hands in
        any reaction that isn't the bot's own."""
        item = event.get("item") or {}
        user, name = event.get("user"), event.get("reaction")
        if item.get("type") != "message" or not item.get("channel") or not item.get("ts") or not name:
            return
        if user == state.bot_user_id or event.get("item_user") not in (None, state.bot_user_id):
            return
        sender = Sender(id=user, name=await state.user_name(user)) if user else None
        await conn.feedback(f"{item['channel']}:{item['ts']}", reaction=name, sender=sender)

    async def transform(self, conn: Connection, event: dict, inbound: Inbound) -> Inbound | None:
        """Change what reaches the agent, or return None to drop it."""
        return inbound

    # -- sending ----------------------------------------------------------------

    async def send(self, conn: Connection, out: Outbound) -> str | None:
        state = self._state.get(conn.id)
        if state is None:
            raise RuntimeError("not connected to Slack")
        if not out.chat:
            raise ValueError("no chat to send to")
        kwargs = {"channel": out.chat, "text": to_mrkdwn(out.text)}
        if out.thread:
            kwargs["thread_ts"] = out.thread
        posted = await state.web.chat_postMessage(**kwargs)
        if out.kind in ("reply", "failed"):
            await state.thinking(out.chat, out.address.get("id"), False)
        ts = posted.get("ts") if posted is not None and hasattr(posted, "get") else None
        return f"{out.chat}:{ts}" if ts else None


class _SlackState:
    """One Slack workspace connection: its client and small caches."""

    def __init__(self, web, bot_user_id: str):
        self.web = web
        self.bot_user_id = bot_user_id
        self._users: dict[str, str | None] = {}
        self._channels: dict[str, str | None] = {}

    async def user_name(self, user_id: str | None) -> str | None:
        if not user_id:
            return None
        if user_id not in self._users:
            try:
                user = (await self.web.users_info(user=user_id))["user"]
                profile = user.get("profile") or {}
                self._users[user_id] = profile.get("display_name") or user.get("real_name") or user.get("name")
            except Exception:
                self._users[user_id] = None
        return self._users[user_id]

    async def channel_name(self, channel: str) -> str | None:
        if channel not in self._channels:
            try:
                info = (await self.web.conversations_info(channel=channel))["channel"]
                self._channels[channel] = f"#{info['name']}" if info.get("name") else None
            except Exception:
                self._channels[channel] = None
        return self._channels[channel]

    async def resolve_mentions(self, text: str) -> str:
        ids = set(re.findall(r"<@(\w+)>", text))
        for uid in ids:
            name = await self.user_name(uid)
            if name:
                text = text.replace(f"<@{uid}>", f"@{name}")
        return text

    async def spoke_in_thread(self, channel: str, thread_ts: str) -> bool:
        try:
            replies = await self.web.conversations_replies(channel=channel, ts=thread_ts, limit=50)
            return any(m.get("user") == self.bot_user_id for m in replies.get("messages", []))
        except Exception:
            return False

    async def thinking(self, channel: str | None, message_id: str | None, on: bool) -> None:
        """Show or clear the working reaction on the message a run answers."""
        if not channel or not message_id or ":" not in message_id:
            return
        ts = message_id.split(":", 1)[1]
        try:
            if on:
                await self.web.reactions_add(channel=channel, timestamp=ts, name=THINKING)
            else:
                await self.web.reactions_remove(channel=channel, timestamp=ts, name=THINKING)
        except Exception:
            pass
