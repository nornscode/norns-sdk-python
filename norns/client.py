"""Norns client — worker and client for the Norns durable agent runtime."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import stat
import time
import re
import tempfile
import uuid
from collections import OrderedDict
from contextvars import ContextVar
from collections.abc import Generator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import litellm
import websockets
import websockets.sync.client

from norns.agent import Agent, ToolDef
from norns.code import Paused
from norns.connectors.gateway import Gateway
from norns.models import (
    AgentResponse,
    ConversationResponse,
    EventResponse,
    ForkResult,
    MessageResult,
    RunResponse,
    StreamEvent,
    WaitingFor,
)

MAX_REMEMBERED_RESULTS = 512


class _CompletedCalls:
    """What this worker has already done, by idempotency key.

    Kept on disk, because the case it exists for is the worker dying: core
    re-dispatches the call it was holding, and a worker that came back with
    an empty head would do the side effect a second time — which is the exact
    thing the key is supposed to prevent.

    It is a crash guard, not a ledger. Bounded, best-effort, and never allowed
    to take a worker down: if the file cannot be read or written, or the dir
    or file could have been written by another user, the worker runs with
    memory alone and says so once.
    """

    def __init__(self, path: Path | None, limit: int = MAX_REMEMBERED_RESULTS):
        self.path = path
        self.limit = limit
        self._entries: OrderedDict[str, dict] = OrderedDict()
        if self.path:
            try:
                _ensure_private_dir(self.path.parent)
            except (OSError, InsecureStateError) as e:
                # Fail closed: a dir someone else could have written to may
                # hold forged records that would make this worker skip calls.
                logger.error(f"{e}; completed calls will be kept in memory only")
                self.path = None
        self._load()

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __getitem__(self, key: str) -> dict:
        return dict(self._entries[key])

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, key: str, result: dict) -> None:
        self._entries[key] = result
        while len(self._entries) > self.limit:
            self._entries.popitem(last=False)
        self._save()

    def _load(self) -> None:
        if not self.path:
            return
        try:
            # Only group/other *write* is refused: earlier versions wrote the
            # file 0644, into a dir that was already 0700.
            _check_private(self.path, os.lstat(self.path), stat.S_ISREG, "a regular file", 0o022)
            with open(self.path, opener=_nofollow) as f:
                for key, result in json.load(f).items():
                    self._entries[key] = result
            logger.debug(f"Loaded {len(self._entries)} completed call(s) from {self.path}")
        except FileNotFoundError:
            pass
        except InsecureStateError as e:
            logger.error(f"{e}; ignoring it and starting with no memory of completed calls")
        except Exception as e:
            logger.warning(f"Could not read {self.path} ({e}); starting with no memory of completed calls")

    def _save(self) -> None:
        if not self.path:
            return
        try:
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", opener=_private_nofollow) as f:
                json.dump(self._entries, f)
            os.replace(tmp, self.path)
        except Exception as e:
            logger.warning(f"Could not write {self.path} ({e}); completed calls will not survive a restart")
            self.path = None


class InsecureStateError(Exception):
    """The worker state dir or file could be (or have been) written by
    someone else, so what it says this worker already did can't be trusted."""


def _check_private(path: Path, st: os.stat_result, is_kind, kind: str, forbidden: int) -> None:
    """Raise unless `st` is a `kind` owned by this user with none of the
    `forbidden` mode bits. Ownership and modes are POSIX-only."""
    if stat.S_ISLNK(st.st_mode):
        raise InsecureStateError(f"Norns state path {path} is a symlink; refusing to use it")
    if not is_kind(st.st_mode):
        raise InsecureStateError(f"Norns state path {path} is not {kind}; refusing to use it")
    if not hasattr(os, "getuid"):
        return
    if st.st_uid != os.getuid():
        raise InsecureStateError(
            f"Norns state path {path} is owned by uid {st.st_uid}, not this user "
            f"(uid {os.getuid()}); refusing to use it"
        )
    if st.st_mode & forbidden:
        raise InsecureStateError(
            f"Norns state path {path} has mode {stat.S_IMODE(st.st_mode):o}, which lets other "
            f"users in; refusing to use it (restrict it to its owner, or remove it)"
        )


def _nofollow(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))


def _private_nofollow(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)


def _ensure_private_dir(path: Path) -> None:
    """Create the state dir 0700, then make sure it is really ours: another
    local user could have made it first (or put a symlink there) and filled
    it with forged completed-call records."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_private(path, os.lstat(path), stat.S_ISDIR, "a directory", 0o077)


def _completed_calls_path(worker_id: str) -> Path | None:
    """Where a worker keeps what it has already done.

    `NORNS_STATE_DIR` if set, else a per-user directory under the system temp
    dir — enough to outlive the process, which is the failure this guards, and
    nothing a project has to clean up.
    """
    base = os.environ.get("NORNS_STATE_DIR")
    if base == "":
        return None
    if base:
        root = Path(base)
    else:
        # The temp dir is shared by every user on the host; a shared state
        # dir would let one user's file decide what another's worker skips.
        user = os.getuid() if hasattr(os, "getuid") else os.environ.get("USERNAME", "")
        root = Path(tempfile.gettempdir()) / f"norns-worker-state-{user}"
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", worker_id)[:120]
    return root / f"{safe}.completed.json"

logger = logging.getLogger("norns")


class JoinError(Exception):
    """The worker channel join was rejected for a non-retryable reason
    (invalid claim token, destroyed or missing gard, bad registration)."""


class JoinRetryable(Exception):
    """The join failed for a reason a reconnect can fix (e.g. the previous
    incarnation's disconnect hasn't been processed yet)."""


class GardDestroyed(Exception):
    """The gard this worker claimed was destroyed while it was connected."""


class KeyRevoked(Exception):
    """The scoped key this worker joined on was revoked while it was
    connected. Reconnecting with it can never succeed."""


# A key issued by POST /api/v2/keys with a worker scope. It opens the
# worker socket and nothing else, so a worker holding one must not try the
# REST API. See docs/gards.md § Scoped Worker Keys in nornscode/norns.
SCOPED_KEY_PREFIX = "nrnw_"


def _segment(value: int | str) -> str:
    """One URL path segment from a caller-supplied id or key. Every byte is
    escaped, and "", "." and ".." are refused: quote() leaves dots alone, so
    a key of ".." would address the parent resource (DELETE on a conversation
    would delete the agent)."""
    text = str(value)
    if text in ("", ".", "..") or "/" in text:
        raise ValueError(f"Not a valid path segment: {value!r}")
    return quote(text, safe="")


_UNSET = object()

_current_run: ContextVar[int | None] = ContextVar("norns_current_run", default=None)
_current_caller: ContextVar[dict | None] = ContextVar("norns_current_caller", default=None)
_current_credentials: ContextVar[dict | None] = ContextVar("norns_current_credentials", default=None)
_current_gateway: ContextVar[str | None] = ContextVar("norns_current_gateway", default=None)
_current_task: ContextVar[dict | None] = ContextVar("norns_current_task", default=None)


def tool_settings() -> dict:
    """The serving agent's settings for this tool's pack, or {}.

    Set on the definition (``Agent(settings={"github": {"repos": [...]}})``)
    and sent by Norns with each call to a tool in that pack, never written
    by the model. A tool shared by many agents scopes itself with them and
    refuses anything outside them. {} outside a tool, for a tool in no pack,
    when the agent sets none, or from a server that predates settings.
    """
    task = _current_task.get() or {}
    settings = task.get("settings")
    return dict(settings) if isinstance(settings, dict) else {}


def current_agent_id() -> int | None:
    """The Agent whose run this tool call serves, or None outside a tool (or
    from a server that predates it). Key anything a shared worker stores by it."""
    return (_current_task.get() or {}).get("agent_id")


def current_subagent_id() -> int | None:
    """The subagent whose run this tool call serves, or None outside a tool."""
    return (_current_task.get() or {}).get("subagent_id")


def current_idempotency_key() -> str | None:
    """The idempotency key Norns issued for this call, or None. Set only for
    side-effecting tools; the same call re-dispatched carries the same key,
    so a tool can pass it on (an API's Idempotency-Key header)."""
    return (_current_task.get() or {}).get("idempotency_key")


def current_run_id() -> int | None:
    """The run whose tool call this code is serving, or None outside a tool.

    Set for the duration of a tool handler (sync or async). `send_message`
    reads it, so a run a tool starts records the run that started it.
    """
    return _current_run.get()


def current_caller() -> dict | None:
    """Who the serving run acts for, or None outside a tool.

    Stamped by the server from what it verified, never from a client field:
    ``{"kind": "person" | "agent" | "trigger" | "api", "id": ..., ...}``. A
    person from a channel has ``name``, ``connection``, ``channel`` and
    ``shared`` (true unless it was a DM). An ``agent`` caller (a sub-agent's
    run) carries ``for``, the caller its parent acted for; use
    ``acting_for()`` for that. Empty dict for runs from servers that
    predate callers.
    """
    return _current_caller.get()


def acting_for() -> dict | None:
    """The caller the serving run ultimately acts for: ``current_caller()``,
    or for a sub-agent's run, the caller its parent acted for."""
    caller = _current_caller.get()
    if isinstance(caller, dict) and caller.get("kind") == "agent" and isinstance(caller.get("for"), dict):
        return caller["for"]
    return caller


def credential(name: str) -> str | None:
    """The stand-in for credential ``name`` in the serving tool call, or None.

    Put it where the real secret would go (an ``Authorization`` header, an
    API key header, a query parameter, Basic auth) and send the request to
    ``gateway_url(host)`` instead of the API: Norns swaps in the secret for
    the credential's hosts only. The stand-in is worthless anywhere else and
    expires with the tool call. None when the agent doesn't name the
    credential (``Agent(credentials=[...])``), this Agent may not use it, or
    the server predates credentials.
    """
    credentials = _current_credentials.get() or {}
    return credentials.get(name)


def gateway_url(host: str, path: str = "") -> str:
    """The gateway address for ``host``: use it as an API client's base URL.

    ``gateway_url("api.github.com")`` is ``<norns url>/gateway/api.github.com``;
    a request there goes on to ``https://api.github.com`` with the stand-ins
    on it replaced by their secrets. Only inside a tool call.
    """
    base = _current_gateway.get()
    if base is None:
        raise RuntimeError("gateway_url() is only available inside a tool call")
    host = host.strip().lower()
    if not host or "/" in host or host.startswith("http"):
        raise ValueError(f"gateway_url takes a bare host like 'api.github.com', got {host!r}")
    return f"{base}/{host}" + (("/" + path.lstrip("/")) if path else "")


def agent_body(agent: Agent) -> dict:
    """An Agent as the REST API and the agent definition take it (a subagent, in the server's words)."""
    model_config = {
        "checkpoint_policy": agent.checkpoint_policy,
        "context_strategy": agent.context_strategy,
        "context_window": agent.context_window,
        "on_failure": agent.on_failure,
        "context_policy": agent.context_policy,
        "max_tokens": agent.max_tokens,
    }
    if agent.input_policy is not None:
        model_config["input_policy"] = agent.input_policy
    if agent.debounce_ms is not None:
        model_config["debounce_ms"] = agent.debounce_ms
    # Policies are only sent when set. The update replaces model_config
    # whole, so dropping one from the Agent drops it on the server too.
    if agent.allowed_tools is not None or agent.packs is not None:
        model_config["tools"] = {"mode": "allowlist", "allowed_tools": list(agent.allowed_tools or [])}
        if agent.packs is not None:
            model_config["tools"]["packs"] = list(agent.packs)
    if agent.builtins is not None:
        model_config.setdefault("tools", {})["builtins"] = list(agent.builtins)
    if agent.owners is not None:
        model_config.setdefault("tools", {})["owners"] = list(agent.owners)
    if agent.caller_rules is not None:
        model_config.setdefault("tools", {})["caller_rules"] = [dict(r) for r in agent.caller_rules]
    if agent.credentials is not None:
        model_config.setdefault("tools", {})["credentials"] = list(agent.credentials)
    if agent.load_tools is not None:
        model_config.setdefault("tools", {})["load"] = agent.load_tools
    if agent.always_loaded is not None:
        model_config.setdefault("tools", {})["always_loaded"] = list(agent.always_loaded)
    if agent.code:
        model_config.setdefault("tools", {})["code"] = True
    if agent.settings is not None:
        model_config.setdefault("tools", {})["settings"] = {k: dict(v) for k, v in agent.settings.items()}
    if agent.subagents is not None:
        model_config["subagents"] = agent.subagents
    if agent.subagent_conversation is not None:
        model_config["subagent_conversation"] = agent.subagent_conversation
    body = {
        "name": agent.name,
        "system_prompt": agent.system_prompt,
        "model": agent.model,
        "max_steps": agent.max_steps,
        "model_config": model_config,
    }
    if agent.family is not None:
        body["family"] = agent.family
    if agent.role is not None:
        body["role"] = agent.role
    if agent.purpose is not None:
        body["purpose"] = agent.purpose
    return body


def definition_body(
    agents: list[Agent],
    channels: dict[str, list[str]] | list[dict] | None = None,
    name: str | None = None,
    doors: dict[str, str] | list[dict] | None = None,
) -> dict:
    """The body of PUT /api/v2/agents/:agent."""
    body: dict[str, Any] = {
        "subagents": [agent_body(a) for a in agents],
        "channels": _channels_body(channels),
    }
    if doors:
        body["doors"] = _doors_body(doors)
    if name is not None:
        body["name"] = name
    return body


def _doors_body(doors) -> list[dict]:
    """Doors as a dict of door name to the agent that answers there
    (`{"family": "pls-family"}`), or a list of `{"name", "subagent"}` maps.
    Another Agent asks at a door with `ask_agent`, once this Agent granted
    it (`NornsClient.grant`)."""
    if isinstance(doors, dict):
        return [{"name": n, "subagent": sub} for n, sub in doors.items()]
    return [dict(d) for d in doors]


def _channels_body(channels) -> list[dict]:
    """Channels as a dict of name to the agents it reaches (the ways in an
    app runs itself), or a list of channel maps, which may name a
    `connection` to route from (see docs/connections.md in Norns)."""
    if not channels:
        return []
    if isinstance(channels, dict):
        return [{"name": n, "to": list(to)} for n, to in channels.items()]
    return [dict(c) for c in channels]


def _scoped_key(api_key: str) -> bool:
    return api_key.startswith(SCOPED_KEY_PREFIX)


def _agent_list(agents: Agent | list[Agent] | tuple[Agent, ...]) -> list[Agent]:
    """One agent or several, as a list. Names must be unique: the second
    would overwrite the first on the server."""
    items = [agents] if isinstance(agents, Agent) else list(agents)
    if not items:
        raise ValueError("A worker needs at least one Agent")
    names = [a.name for a in items]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"Agent names must be unique on one worker: {dupes}")
    return items


def _tools_by_name(agents: list[Agent]) -> dict[str, ToolDef]:
    """Every agent's tools, one per name. A tool_task names only the tool,
    so two different tools under one name can't both be served."""
    tools: dict[str, ToolDef] = {}
    owners: dict[str, str] = {}
    for agent in agents:
        for t in agent.tools:
            existing = tools.setdefault(t.name, t)
            owners.setdefault(t.name, agent.name)
            if existing != t:
                raise ValueError(
                    f"Agents '{owners[t.name]}' and '{agent.name}' have different tools "
                    f"named '{t.name}'; tools are dispatched by name, so share one ToolDef or rename one"
                )
    return tools


# Where each provider's API lives under its host, as LiteLLM wants the base
# URL. Anthropic's has none: LiteLLM appends /v1/messages itself.
_MODEL_KEY_BASE_PATHS = {
    "anthropic": "",
    "openai": "/v1",
    "openrouter": "/api/v1",
    "xai": "/v1",
    "deepseek": "/v1",
    "mistral": "/v1",
}


def _model_key_kwargs(task: dict, model: str, norns_url: str) -> dict:
    """LiteLLM arguments for a call on the Agent's own model key, or {}.

    Core puts ``model_key`` on an LLM task when the Agent brings its own key
    for the model's provider: ``{"provider", "key", "host"}``, where ``key``
    is a stand-in. The call then goes through the Norns gateway, which swaps
    in the real key; this worker never holds it. Used only when LiteLLM's
    provider for ``model`` is the key's provider.
    """
    mk = task.get("model_key")
    if not isinstance(mk, dict):
        return {}
    provider, key, host = mk.get("provider"), mk.get("key"), mk.get("host")
    if not (provider and key and host) or model.split("/", 1)[0] != provider:
        return {}
    if provider not in _MODEL_KEY_BASE_PATHS:
        return {}
    return {"api_key": key, "api_base": f"{norns_url}/gateway/{host}{_MODEL_KEY_BASE_PATHS[provider]}"}


def _llm_provider(agents: list[Agent]) -> str:
    """The provider for model names without a "provider/" prefix. An
    llm_task carries the model, not the agent's llm_provider, so every agent
    relying on llm_provider must agree; prefix the model to mix providers."""
    providers = {a.llm_provider for a in agents if "/" not in a.model}
    if len(providers) > 1:
        raise ValueError(
            f"Agents on one worker disagree on llm_provider ({sorted(providers)}); "
            'give their models a provider prefix instead, e.g. "openai/gpt-4o"'
        )
    if providers:
        return providers.pop()
    return agents[0].llm_provider if agents else "anthropic"


class Norns:
    """Client for the Norns durable agent runtime.

    Usage:
        norns = Norns("http://localhost:4000", api_key="nrn_...")

        @tool
        def search(query: str) -> str:
            ...

        agent = Agent(name="bot", tools=[search], ...)
        norns.run(agent, llm_api_key="sk-ant-...")
    """

    def __init__(self, url: str, *, api_key: str | None = None):
        self.url = url.rstrip("/")
        self.api_key = api_key or os.environ.get("NORNS_API_KEY", "")
        self._ws_url = self.url.replace("http://", "ws://").replace("https://", "wss://")
        self._gard: str | int | None = None
        self._claim_token: str | None = None
        self._capabilities: list[str] = ["llm", "tools"]
        self._connectors: list = []
        self._serve_agents: str | list | None = None
        self._ws = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._shutdown: asyncio.Event | None = None
        self._shutdown_timeout = 30.0
        # What this worker has already done, by the idempotency key core
        # issued. Opened once the worker id is known (see _connect_and_serve).
        self._completed = _CompletedCalls(None)
        # The message list core last sent us, per run (fresh per connection).
        self._history = _HistoryCache()

    def run(
        self,
        agent: Agent | list[Agent] | tuple[Agent, ...],
        *,
        llm_api_key: str | None = None,
        worker_id: str | None = None,
        gard: str | int | None = None,
        claim_token: str | None = None,
        capabilities: list[str] | None = None,
        shutdown_timeout: float | None = None,
        realm: str | None = None,
        channels: dict[str, list[str]] | list[dict] | None = None,
        connectors: list | None = None,
        serve_agents: str | list | None = None,
        doors: dict[str, str] | list[dict] | None = None,
    ):
        """Connect as a worker, register the agent, and handle tasks until
        told to stop.

        `connectors` (see `norns.connectors`) makes this worker a gateway
        too: Norns hands it the account's connections those connectors
        serve, and it holds their listeners. `serve_agents` is the agent
        scope to join with ("all", or ids/slugs); a connection open to every
        agent is held only by a worker serving "all".

        With `realm`, the agents are pushed as that realm's whole definition
        in one call (see `NornsClient.define`): each push that changes
        something is a new version, and agents an earlier push declared but
        this one drops are archived. `channels` names the ways in, each to
        the agents it reaches. `doors` names the agents other Agents may ask
        (`{"family": "pls-family"}`, see `NornsClient.grant`). Without
        `realm`, each agent is created or updated on its own, as before.

        Auto-creates the agent via REST if it doesn't exist yet.
        This blocks — like a Temporal worker.

        A worker holding a scoped key (`nrnw_...`, issued for one gard's
        worker) skips the registration: the key can open the worker socket
        and nothing else, so the agent definitions have to be registered by
        whoever holds the tenant key. Everything else works as before.

        `capabilities` says what this worker serves, `["llm", "tools"]` by
        default; pass `["tools"]` for a worker with no LLM access. A scoped
        key lists the capabilities it allows, and a join asking for more is
        refused.

        Pass a list of agents to serve several from one process. Each is
        created or updated, and the worker registers the union of their
        tools. Tools are dispatched by name, so two different tools with the
        same name raise here, before connecting. Agents whose model has no
        "provider/" prefix must share one llm_provider.

        On SIGTERM or SIGINT (or `shutdown()`) the worker drains: it tells
        Norns to stop sending it work, finishes the tasks it already holds
        — up to `shutdown_timeout` seconds (default 30, or
        NORNS_SHUTDOWN_TIMEOUT) — reports their results, leaves the channel,
        and returns. Tasks still running at the deadline are dropped; Norns
        re-dispatches them. A second signal exits immediately.

        Pass gard and claim_token (both from POST /api/v2/gards, usually
        handed to the worker by the provisioner) to claim a gard: all tool
        dispatch for runs bound to that gard comes to this worker, and only
        to it. A worker without a gard only serves no-gard runs.

        LLM API keys are read from environment variables by LiteLLM
        (ANTHROPIC_API_KEY, OPENAI_API_KEY, etc.). The llm_api_key
        parameter is accepted for backwards compatibility but ignored.
        """
        # Suppress noisy LiteLLM logs
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)
        logging.getLogger("litellm").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)

        self._connectors = list(connectors or [])
        self._serve_agents = serve_agents
        agents = _agent_list(agent) if (agent or not self._connectors) else []
        # A bad combination fails before anything reaches the server.
        _tools_by_name(agents)
        _llm_provider(agents)
        if not agents:
            pass  # a gateway alone has no definitions to register
        elif _scoped_key(self.api_key):
            logger.info(
                "Worker key is scoped (nrnw_): skipping agent registration. "
                "Register the agent definitions with a tenant key."
            )
        elif realm is not None:
            self._push_definition(realm, agents, channels, doors)
        else:
            for a in agents:
                self._ensure_agent(a)
        if capabilities is not None:
            unknown = sorted(set(capabilities) - {"llm", "tools"})
            if unknown or not capabilities:
                raise ValueError(f'capabilities must be a non-empty subset of ["llm", "tools"], got {capabilities}')
            self._capabilities = list(dict.fromkeys(capabilities))
        # NORNS_GARD / NORNS_GARD_CLAIM_TOKEN mirror NORNS_WORKER_ID below:
        # a provisioner (volund) hands the worker its gard through the
        # environment so scaffolded workers need no code changes.
        self._gard = gard or os.environ.get("NORNS_GARD")
        self._claim_token = claim_token or os.environ.get("NORNS_GARD_CLAIM_TOKEN")

        # NORNS_WORKER_ID lets a provisioner give the worker a stable
        # identity (volund sets it to the deployment name) so operators
        # can join "container running" with "worker connected".
        wid = (
            worker_id
            or os.environ.get("NORNS_WORKER_ID")
            or f"python-worker-{uuid.uuid4().hex[:8]}"
        )

        if shutdown_timeout is None:
            shutdown_timeout = float(os.environ.get("NORNS_SHUTDOWN_TIMEOUT", "30"))
        self._shutdown_timeout = shutdown_timeout

        try:
            asyncio.run(self._run_loop(agents, wid))
        except KeyboardInterrupt:
            # Only reachable where signal handlers can't be installed
            # (Windows, non-main thread): there is no drain, just exit.
            logger.info("Worker shutting down.")

    def run_gateway(
        self,
        connectors: list,
        *,
        worker_id: str | None = None,
        serve_agents: str | list = "all",
        shutdown_timeout: float | None = None,
    ):
        """Run only as a gateway: hold the connections `connectors` serve,
        with no agents and no LLM. Blocks like `run`.

            from norns.connectors.slack import SlackConnector
            Norns(url, api_key=key).run_gateway([SlackConnector()])
        """
        if not connectors:
            raise ValueError("run_gateway needs at least one connector")
        self.run(
            [],
            worker_id=worker_id,
            capabilities=["tools"],
            connectors=connectors,
            serve_agents=serve_agents,
            shutdown_timeout=shutdown_timeout,
        )

    def shutdown(self):
        """Ask a running worker to drain and stop. Safe from any thread —
        a tool handler can call it, and so can a test. `run()` returns
        once the drain completes."""
        if self._loop is None or self._shutdown is None:
            return
        self._loop.call_soon_threadsafe(self._shutdown.set)

    def register_port(
        self,
        internal_port: int,
        *,
        name: str = "",
        url: str | None = None,
        protocol: str = "http",
    ):
        """Register a service port with Norns for dashboard visibility.

        Requires the worker to be running in a gard — the gard is inferred
        from the connection, so there's nothing to re-specify here. Call this
        from a (sync) tool handler after starting a service; it's
        best-effort, and a rejected registration (e.g. a disallowed URL
        scheme) is logged by the message loop rather than raised.
        """
        if self._gard is None:
            raise RuntimeError("register_port requires the worker to be running in a gard")
        if self._ws is None or self._loop is None:
            raise RuntimeError("register_port requires a connected worker (call from a tool handler)")

        payload = {"internal_port": internal_port, "name": name, "protocol": protocol}
        if url:
            payload["url"] = url

        future = asyncio.run_coroutine_threadsafe(
            self._push("register_port", payload), self._loop
        )
        future.result(timeout=10)

    def _push_definition(
        self,
        realm: str,
        agents: list[Agent],
        channels: dict[str, list[str]] | list[dict] | None,
        doors: dict[str, str] | list[dict] | None = None,
    ):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(base_url=self.url, headers=headers) as client:
            resp = client.put(f"/api/v2/agents/{_segment(realm)}", json=definition_body(agents, channels, doors=doors))
            resp.raise_for_status()
            data = resp.json()["data"]
        if data.get("skipped"):
            # The Agent's definition is edited in Norns (definition_owner
            # "norns"): this push wrote nothing, and the worker still serves.
            logger.warning(f"Agent '{realm}' definition not pushed: {data['skipped']} (stays v{data.get('version')})")
            return
        if data.get("changed"):
            logger.info(f"Agent '{realm}' is now v{data.get('version')}: {data.get('summary') or 'first version'}")
        else:
            logger.info(f"Agent '{realm}' unchanged (v{data.get('version')})")
        for name in data.get("kept") or []:
            logger.warning(f"Agent '{name}' was dropped from the definition but has a run under way; kept for now")

    def _ensure_agent(self, agent: Agent):
        """Create or update the agent via REST API.

        If the agent already exists, updates it to match the current definition.
        This ensures code changes (system_prompt, model, etc.) are always picked up.
        """
        headers = {"Authorization": f"Bearer {self.api_key}"}
        body = agent_body(agent)

        with httpx.Client(base_url=self.url, headers=headers) as client:
            resp = client.get("/api/v2/subagents")
            resp.raise_for_status()
            existing = resp.json().get("data", [])

            for a in existing:
                if a["name"] == agent.name:
                    resp = client.put(f"/api/v2/subagents/{_segment(a['id'])}", json=body)
                    resp.raise_for_status()
                    logger.info(f"Updated agent '{agent.name}' (id={a['id']})")
                    return

            resp = client.post("/api/v2/subagents", json=body)
            resp.raise_for_status()
            created = resp.json()["data"]
            logger.info(f"Created agent '{agent.name}' (id={created['id']})")

    async def _run_loop(self, agents: Agent | list[Agent], worker_id: str):
        """Main event loop: connect, register, handle tasks, reconnect on
        failure, until shutdown is requested."""
        agents = _agent_list(agents) if (agents or not self._connectors) else []
        tools_by_name = _tools_by_name(agents)
        self._llm_provider = _llm_provider(agents)
        self._loop = asyncio.get_running_loop()
        self._shutdown = asyncio.Event()
        installed = self._install_signal_handlers()

        try:
            while not self._shutdown.is_set():
                try:
                    await self._connect_and_serve(agents, worker_id, tools_by_name)
                except (JoinError, GardDestroyed, KeyRevoked):
                    # Retrying can never succeed — surface it instead of spinning.
                    raise
                except JoinRetryable as e:
                    if self._shutdown.is_set():
                        break
                    logger.warning(f"{e}. Retrying in 3s...")
                    await self._sleep_unless_shutdown(3)
                except (websockets.ConnectionClosed, ConnectionError, OSError) as e:
                    if self._shutdown.is_set():
                        break
                    logger.warning(f"Connection lost: {e}. Reconnecting in 3s...")
                    await self._sleep_unless_shutdown(3)
                except Exception as e:
                    if self._shutdown.is_set():
                        break
                    logger.error(f"Unexpected error: {e}. Reconnecting in 5s...")
                    await self._sleep_unless_shutdown(5)
        finally:
            for sig in installed:
                self._loop.remove_signal_handler(sig)
            self._loop = None
            self._shutdown = None

        logger.info("Worker stopped.")

    def _install_signal_handlers(self) -> list[signal.Signals]:
        """Route SIGTERM/SIGINT to a drain. Returns the signals hooked;
        empty where the loop can't do it (Windows, non-main thread)."""
        loop = asyncio.get_running_loop()
        installed = []
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self._on_signal, sig)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
            installed.append(sig)
        return installed

    def _on_signal(self, sig: signal.Signals):
        logger.info(f"Received {sig.name}: shutting down")
        if self._shutdown is not None:
            self._shutdown.set()
        # A second delivery gets the default action (exit now).
        try:
            self._loop.remove_signal_handler(sig)
            signal.signal(sig, signal.SIG_DFL)
        except Exception:
            pass

    async def _sleep_unless_shutdown(self, seconds: float):
        try:
            await asyncio.wait_for(self._shutdown.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    def _join_payload(self, agents: Agent | list[Agent], worker_id: str) -> dict:
        # The server reads only the tools from here; agent definitions,
        # policies included, reach it through _ensure_agent.
        agents = _agent_list(agents) if (agents or not self._connectors) else []
        payload = {
            "worker_id": worker_id,
            "tools": [t.to_registration() for t in _tools_by_name(agents).values()],
            "capabilities": list(self._capabilities),
            # This worker keeps the history it was last sent per run, so core
            # may send later steps as the change only (see _HistoryCache).
            "features": ["message_cache"],
        }

        if self._gard is not None:
            payload["gard"] = self._gard
            payload["claim_token"] = self._claim_token

        if self._connectors:
            payload["connectors"] = [c.declaration() for c in self._connectors]

        if self._serve_agents is not None:
            payload["agents"] = self._serve_agents

        return payload

    async def _connect_and_serve(
        self,
        agents: Agent | list[Agent],
        worker_id: str,
        tools_by_name: dict[str, ToolDef],
    ):
        """Single connection lifecycle: connect, join, handle messages."""
        # Keyed by worker id: core re-dispatches a lost call to whichever
        # worker comes back under that identity, and this is what that worker
        # needs to recognise it.
        if self._completed.path is None and not self._completed:
            self._completed = _CompletedCalls(_completed_calls_path(worker_id))

        ws_url = f"{self._ws_url}/worker/websocket?token={self.api_key}&vsn=2.0.0"

        async with websockets.connect(ws_url) as ws:
            logger.info(f"Connected to {self.url}")
            self._ref_counter = 1

            # Phoenix channel join
            join_msg = json.dumps(
                [None, "1", "worker:lobby", "phx_join", self._join_payload(agents, worker_id)]
            )
            await ws.send(join_msg)

            response = await ws.recv()
            resp_data = json.loads(response)
            self._check_join_reply(resp_data)

            if self._gard is not None:
                logger.info(f"Worker {worker_id} ready (gard {self._gard})")
            else:
                logger.info(f"Worker {worker_id} ready")

            self._ws = ws
            # Core sends deltas only to the connection it sent the history
            # on, so a new connection starts with nothing to be stale.
            self._history = _HistoryCache()

            # Heartbeat task
            heartbeat_task = asyncio.create_task(self._heartbeat(ws))

            # Each task runs as its own asyncio task: a slow tool or LLM
            # call must not block the receive loop, or every other task on
            # this connection (parallel tool calls, other runs) serializes
            # behind it.
            in_flight: set[asyncio.Task] = set()

            def spawn(coro):
                task = asyncio.create_task(coro)
                in_flight.add(task)
                task.add_done_callback(in_flight.discard)

            # Connections Norns hands this worker, if it serves connectors.
            gateway = Gateway(self._connectors, self._push) if self._connectors else None

            # Drains and closes the socket once shutdown is requested; the
            # receive loop below then ends because the connection is gone.
            drain_task = asyncio.create_task(self._drain_on_shutdown(ws, in_flight))

            try:
                async for raw_msg in ws:
                    msg = json.loads(raw_msg)
                    # Phoenix message format: [join_ref, ref, topic, event, payload]
                    if not isinstance(msg, list) or len(msg) < 5:
                        continue

                    _join_ref, _ref, _topic, event, payload = msg

                    if event == "llm_task":
                        spawn(self._run_llm_task(ws, payload))

                    elif event == "tool_task":
                        spawn(self._run_tool_task(ws, payload, tools_by_name))

                    elif event == "connection_start" and gateway is not None:
                        gateway.start(payload)

                    elif event == "connection_stop" and gateway is not None:
                        gateway.stop(payload.get("connection_id"))

                    elif event == "connection_deliver" and gateway is not None:
                        spawn(gateway.deliver(payload))

                    elif event == "phx_reply" and isinstance(payload, dict) and payload.get("status") == "error":
                        # e.g. a rejected register_port — surface it, don't die
                        logger.warning(f"Server rejected a push: {payload.get('response')}")

                    elif event == "gard_destroyed":
                        logger.error("This worker's gard was destroyed — shutting down")
                        raise GardDestroyed(f"gard {self._gard} was destroyed")

                    elif event == "key_revoked":
                        logger.error("This worker's key was revoked — shutting down")
                        raise KeyRevoked("the worker's scoped key was revoked")

                    elif event == "phx_error":
                        logger.error(f"Channel error: {payload}")
                        break

                    elif event == "phx_close":
                        logger.info("Channel closed by server")
                        break

            finally:
                self._ws = None
                if gateway is not None:
                    # Norns hands the connections out again on the next join.
                    gateway.stop_all()
                heartbeat_task.cancel()
                drain_task.cancel()
                # In-flight results can't be delivered on the next
                # connection — the orchestrator re-dispatches on disconnect
                # and idempotency skips completed side effects. (After a
                # drain this set is empty unless the deadline passed.)
                for task in in_flight:
                    task.cancel()

    async def _drain_on_shutdown(self, ws, in_flight: set[asyncio.Task]):
        if self._shutdown is None:  # serving outside run(): nothing to wait for
            return
        await self._shutdown.wait()

        logger.info(
            f"Draining: {len(in_flight)} in-flight task(s), "
            f"up to {self._shutdown_timeout:g}s"
        )
        # Tell Norns to stop dispatching to us. In-flight tasks stay ours;
        # new ones queue for our replacement.
        try:
            await self._push("drain", {})
        except Exception as e:
            logger.warning(f"Could not send drain ({e}); Norns will re-dispatch on disconnect")

        # Wait for what we hold, including anything that raced in before
        # the drain took effect, until the deadline.
        deadline = time.monotonic() + self._shutdown_timeout
        while in_flight:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.wait(set(in_flight), timeout=remaining)

        if in_flight:
            logger.warning(
                f"{len(in_flight)} task(s) still running at the deadline; "
                "dropping them — Norns will re-dispatch"
            )
            for task in in_flight:
                task.cancel()
        else:
            logger.info("Drained; leaving")

        try:
            await self._push("phx_leave", {})
            await ws.close()
        except Exception as e:
            logger.debug(f"Error while leaving: {e}")

    def _check_join_reply(self, msg):
        """Raise on a failed channel join instead of pretending we're ready.

        A gard claim rejection arrives here. `already_claimed` is retryable —
        on a quick reconnect, the server may not have processed the old
        connection's disconnect yet. Everything else (bad token, destroyed or
        missing gard) is fatal: retrying can never succeed.
        """
        if not isinstance(msg, list) or len(msg) < 5:
            return

        payload = msg[4]
        if not isinstance(payload, dict) or payload.get("status") != "error":
            return

        response = payload.get("response") or {}
        reason = response.get("reason", "join rejected")

        if reason == "already_claimed":
            raise JoinRetryable(f"gard claim: {reason}")

        raise JoinError(f"worker join rejected: {reason}")

    async def _push(self, event: str, payload: dict):
        """Send a channel push on the active connection."""
        self._ref_counter += 1
        msg = json.dumps(["1", str(self._ref_counter), "worker:lobby", event, payload])
        await self._ws.send(msg)

    async def _run_llm_task(self, ws, payload: dict):
        """Handle one llm_task to completion: execute, log, send the result."""
        resolved = self._history.resolve(payload)
        if resolved is None:
            # The delta was built on a history this worker no longer holds.
            # Core resends the whole list at the same step; no retry counted.
            logger.info("LLM task arrived as a delta on an unknown base; asking for the full history")
            await self._try_send_result(ws, payload, {"status": "error", "error": "message_cache_miss"})
            return
        payload = resolved

        tools_list = [t.get("name") for t in payload.get("tools", [])]
        logger.info(
            f"LLM call → {payload.get('model', '?')} "
            f"({len(payload.get('messages', []))} messages, {len(tools_list)} tools)"
        )
        result = await self._handle_llm_task(payload)
        finish = result.get("finish_reason", result.get("status", "?"))
        logger.info(f"LLM done → {finish}")
        await self._try_send_result(ws, payload, result)

    async def _run_tool_task(self, ws, payload: dict, tools_by_name: dict[str, ToolDef]):
        """Handle one tool_task to completion: execute, log, send the result."""
        tool_name = payload.get("tool_name", "?")
        logger.info(f"Tool call → {tool_name}")
        result = await self._handle_tool_task(payload, tools_by_name)
        status = result.get("status", "?")
        preview = str(result.get("result", result.get("error", "")))[:80]
        logger.info(f"Tool done → {tool_name}: {status} {preview}")
        await self._try_send_result(ws, payload, result)

    async def _try_send_result(self, ws, task: dict, result: dict):
        """Send a result, tolerating a connection that died mid-task."""
        try:
            await self._send_result(ws, task, result)
        except Exception as e:
            logger.warning(
                f"Could not deliver result for task {task.get('task_id', '?')} "
                f"({e}); the orchestrator re-dispatches it on reconnect"
            )

    async def _handle_llm_task(self, task: dict) -> dict:
        """Execute an LLM call via LiteLLM.

        Receives provider-neutral format from Norns, calls the LLM via LiteLLM
        (which handles provider-specific translation), and returns the result
        in neutral format.
        """
        try:
            raw_model = task.get("model", "claude-sonnet-5")
            # LiteLLM expects provider/model format
            if "/" not in raw_model:
                model = f"{self._llm_provider}/{raw_model}"
            else:
                model = raw_model
            if task.get("purpose") == "compact":
                return await self._handle_compaction_task(task, model)
            own_key = _model_key_kwargs(task, model, self.url)

            # Core sends the def's prompt verbatim and never writes prose for
            # the model: the worker composes the prompt, renders kinded
            # messages, elides old tool results, and decides the final output.
            system_prompt = _compose_system_prompt(task)
            messages = _messages_for_task(task)
            tools = task.get("tools", [])

            # Prepend system prompt as a system message
            llm_messages: list[dict] = []
            if system_prompt:
                llm_messages.append({"role": "system", "content": system_prompt})
            llm_messages.extend(_to_litellm_messages(messages))

            kwargs: dict[str, Any] = {
                "model": model,
                "max_tokens": _max_tokens(task),
                "messages": llm_messages,
                "cache_control_injection_points": _cache_breakpoints(llm_messages),
            }
            if tools:
                kwargs["tools"] = _to_litellm_tools(tools)
            kwargs.update(own_key)

            response = await asyncio.to_thread(litellm.completion, **kwargs)
            result = _from_litellm_response(response)
            result["final_output"] = _final_output(messages, result.get("content", ""))
            if own_key:
                # The call went out on the Agent's key: core bills it to the
                # Agent, not to whoever runs this worker.
                result["model_key"] = "agent"
            return result

        except Exception as e:
            logger.error(f"LLM error: {e}")
            return {"status": "error", "error": str(e)}

    async def _handle_compaction_task(self, task: dict, model: str) -> dict:
        """Fold the history core sent into a summary it will carry forward.

        Core never reads the messages or the summary; this worker writes
        the prose and returns it as content.
        """
        llm_messages: list[dict] = []
        system_prompt = _compose_compaction_prompt(task)
        if system_prompt:
            llm_messages.append({"role": "system", "content": system_prompt})
        llm_messages.extend(_to_litellm_messages(_compaction_messages(task)))

        own_key = _model_key_kwargs(task, model, self.url)
        response = await asyncio.to_thread(
            litellm.completion, model=model, max_tokens=_max_tokens(task), messages=llm_messages, **own_key
        )
        result = _from_litellm_response(response)
        compacted = {
            "status": "ok",
            "content": result.get("content", ""),
            "finish_reason": "stop",
            "usage": result.get("usage", {}),
        }
        if "model" in result:
            compacted["model"] = result["model"]
        if own_key:
            compacted["model_key"] = "agent"
        return compacted

    async def _handle_tool_task(self, task: dict, tools: dict[str, ToolDef]) -> dict:
        """Execute a tool call, unless we already did this exact one.

        A key on the task means core considers the call side-effecting and
        has named it: same run, same step, same tool call, same key, however
        many times it is dispatched. Core cannot know whether the effect
        landed — if the result never reached it, it re-dispatches — so this
        worker is the only party that can answer, and it answers from what
        it kept rather than doing the thing twice.
        """
        tool_name = task.get("tool_name", task.get("name", ""))
        input_data = task.get("input", {})
        key = task.get("idempotency_key")

        if key and key in self._completed:
            logger.info(f"Tool {tool_name}: already done ({key}), reusing the result")
            return dict(self._completed[key])

        tool = tools.get(tool_name)
        if tool is None:
            return {"status": "error", "error": f"Unknown tool: {tool_name}"}

        # The serving run, for current_run_id(). to_thread copies the context,
        # so sync handlers see it too.
        token = _current_run.set(task.get("run_id"))
        caller_token = _current_caller.set(task.get("caller"))
        credentials_token = _current_credentials.set(task.get("credentials") or {})
        gateway_token = _current_gateway.set(f"{self.url}/gateway")
        task_token = _current_task.set(task)
        try:
            # Run the handler — support both sync and async
            if asyncio.iscoroutinefunction(tool.handler):
                result = await tool.handler(**input_data)
            else:
                result = await asyncio.to_thread(tool.handler, **input_data)

            # run_code (norns.code): the program stopped at tool calls,
            # which Norns runs and then sends the program back. Never
            # remembered: the same task with a longer journal is new work.
            if isinstance(result, Paused):
                return {"status": "paused", "calls": result.calls}

            return self._remember(key, {"status": "ok", "result": str(result)})

        except Exception as e:
            logger.error(f"Tool {tool_name} failed: {e}")
            # Failures are not remembered: a retry of something that did not
            # happen should happen.
            return {"status": "error", "error": str(e)}
        finally:
            _current_run.reset(token)
            _current_caller.reset(caller_token)
            _current_credentials.reset(credentials_token)
            _current_gateway.reset(gateway_token)
            _current_task.reset(task_token)

    def _remember(self, key: str | None, result: dict) -> dict:
        if key:
            self._completed.add(key, dict(result, duplicate=True))
        return result

    async def _send_result(self, ws, task: dict, result: dict):
        """Send a task result back to the orchestrator."""
        task_id = task.get("task_id", "")
        result["task_id"] = task_id

        self._ref_counter += 1
        ref = str(self._ref_counter)
        msg = json.dumps(["1", ref, "worker:lobby", "tool_result", result])
        await ws.send(msg)
        logger.debug(f"Sent result for task {task_id}: {result.get('status')}")

    async def _heartbeat(self, ws):
        """Send Phoenix heartbeat to keep the connection alive."""
        ref = 100
        while True:
            await asyncio.sleep(30)
            ref += 1
            msg = json.dumps([None, str(ref), "phoenix", "heartbeat", {}])
            try:
                await ws.send(msg)
            except Exception:
                break


def _origin_refused(resp: httpx.Response) -> bool:
    if resp.status_code != 422:
        return False
    try:
        error = resp.json().get("error")
    except ValueError:
        return False
    return isinstance(error, dict) and "origin_run_id" in error


def _parse_run(data: dict) -> RunResponse:
    return RunResponse(
        run_id=data["id"],
        status=data["status"],
        output=data.get("output"),
        agent_id=data["subagent_id"],
        conversation_id=data.get("conversation_id"),
        trigger_type=data.get("trigger_type", "message"),
        inserted_at=data["inserted_at"],
        waiting_for=WaitingFor.from_dict(data.get("waiting_for")),
        superseded_by_run_id=data.get("superseded_by_run_id"),
        caller=data.get("caller") or {},
        outcomes=data.get("outcomes") or [],
    )


class NornsClient:
    """Client for interacting with Norns agents.

    This is the client — it sends messages and queries results.
    For running a worker, use the Norns class instead.

    Usage:
        client = NornsClient("http://localhost:4000", api_key="nrn_...")
        run = client.send_message("support-bot", "Hello!")
        result = client.send_message("support-bot", "Hello!", wait=True)
    """

    def __init__(self, url: str, *, api_key: str | None = None):
        self.base_url = url.rstrip("/")
        self.api_key = api_key or os.environ.get("NORNS_API_KEY", "")
        self._ws_url = self.base_url.replace("http://", "ws://").replace("https://", "wss://")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )

    def close(self):
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        """Make an authenticated HTTP request."""
        response = self._client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    # --- Agent Management ---

    def list_agents(self) -> list[AgentResponse]:
        """List all agents."""
        resp = self._request("GET", "/api/v2/subagents")
        return [_parse_agent(a) for a in resp.json()["data"]]

    def get_agent(self, id_or_name: int | str) -> AgentResponse:
        """Get an agent by ID or name.

        If a string is passed, resolves by listing agents and filtering by name.
        """
        if isinstance(id_or_name, int):
            resp = self._request("GET", f"/api/v2/subagents/{_segment(id_or_name)}")
            return _parse_agent(resp.json()["data"])

        agents = self.list_agents()
        for agent in agents:
            if agent.name == id_or_name:
                return agent
        raise ValueError(f"Agent not found: {id_or_name}")

    def _resolve_agent_id(self, agent: int | str) -> int:
        """Resolve an agent identifier to an integer ID."""
        if isinstance(agent, int):
            return agent
        return self.get_agent(agent).id

    # --- Sending Messages ---

    def send_message(
        self,
        agent: int | str,
        content: str,
        *,
        conversation_key: str | None = None,
        wait: bool = False,
        timeout: float = 30,
        source: str | None = None,
        origin_run_id: int | None = None,
        input_policy: str | None = None,
    ) -> MessageResult:
        """Send a message to an agent.

        Args:
            agent: Agent ID (int) or name (str).
            content: The message content.
            conversation_key: Optional key for multi-turn conversations.
            wait: If True, poll until the run completes or times out.
            timeout: Seconds to wait when wait=True.
            source: A short label for where the message came from ("signal",
                "web"), recorded as the run's origin.
            origin_run_id: The run that started this one. Defaults to the
                run whose tool call is sending it, when called from a tool
                handler; a run in another realm is left off.
            input_policy: "queue", "steer" or "interrupt" for this message
                only; otherwise the agent's own policy applies.

        Returns:
            MessageResult with run_id, status, and output (if wait=True and completed).
        """
        agent_id = self._resolve_agent_id(agent)
        body: dict[str, Any] = {"content": content}
        if conversation_key is not None:
            body["conversation_key"] = conversation_key
        if source is not None:
            body["source"] = source
        if input_policy is not None:
            body["input_policy"] = input_policy
        implied = origin_run_id is None
        origin = current_run_id() if implied else origin_run_id
        if origin is not None:
            body["origin_run_id"] = origin

        path = f"/api/v2/subagents/{_segment(agent_id)}/messages"
        resp = self._client.request("POST", path, json=body)
        if implied and origin is not None and _origin_refused(resp):
            # The serving run is in another realm: send without it.
            body.pop("origin_run_id")
            resp = self._client.request("POST", path, json=body)
        resp.raise_for_status()
        data = resp.json()
        run_id = data["run_id"]
        status = data.get("status", "accepted")

        if not wait:
            return MessageResult(
                run_id=run_id,
                status=status,
                output=None,
                conversation_key=conversation_key,
            )

        # Poll until the run stops progressing, or we time out.
        # "waiting" is not terminal, but the agent is parked on a question and
        # won't move until someone answers — so it stops the wait too.
        deadline = time.monotonic() + timeout
        poll_interval = 0.5
        while time.monotonic() < deadline:
            run = self.get_run(run_id)
            # A newer message took over (input policy steer): the run that
            # answers is the one to wait for. Under steer several sends can
            # end on the same run (a message that lands while tools run is
            # taken into the run under way, and both are then superseded by
            # one successor), so a caller posts a run's answer once per run_id.
            if run.status == "superseded" and run.superseded_by_run_id:
                run_id = run.superseded_by_run_id
                continue
            # Superseded with no successor: interrupt, nothing will answer.
            if run.status in ("completed", "failed", "error", "waiting", "superseded"):
                return MessageResult(
                    run_id=run_id,
                    status=run.status,
                    output=run.output,
                    conversation_key=conversation_key,
                    waiting_for=run.waiting_for,
                )
            time.sleep(poll_interval)
            poll_interval = min(poll_interval * 1.5, 3.0)

        raise TimeoutError(f"Run {run_id} did not complete within {timeout}s")

    # --- Realm definitions ---

    def define(
        self,
        realm: str,
        agents: list[Agent],
        *,
        channels: dict[str, list[str]] | list[dict] | None = None,
        name: str | None = None,
        doors: dict[str, str] | list[dict] | None = None,
    ) -> dict:
        """Declare a realm's agents in one call, as its next version.

        Creates or updates every agent in `agents` and archives the ones an
        earlier definition declared that this one leaves out. `channels`
        names the ways in, each to the agents it reaches:
        `{"signal": ["fulla"], "web": ["fulla-public"]}`. A key for all
        realms creates the realm if `realm` is a new slug (named `name`).
        `doors` names the agents other Agents may ask with `ask_agent`:
        `{"family": "pls-family"}`.

        Returns the server's answer: version, changed, diff, summary, kept
        and agents.
        """
        body = definition_body(_agent_list(agents), channels, name, doors)
        resp = self._request("PUT", f"/api/v2/agents/{_segment(realm)}", json=body)
        return resp.json()["data"]

    # --- Grants: who may ask whom ---

    def grant(self, agent: str, from_agent: str, door: str, *, expires_at: str | None = None) -> dict:
        """Let `from_agent` ask `agent` at `door` (one of `agent`'s declared
        doors). Made with a key that can see `agent`: the Agent being asked
        decides. `expires_at` is an ISO 8601 time."""
        body: dict[str, Any] = {"from": from_agent, "door": door}
        if expires_at is not None:
            body["expires_at"] = expires_at
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/grants", json=body)
        return resp.json()["data"]

    def list_grants(self, agent: str) -> dict:
        """`agent`'s doors, who may ask it (`incoming`) and whom it may ask
        (`outgoing`)."""
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/grants")
        return resp.json()["data"]

    def revoke_grant(self, agent: str, grant_id: int) -> None:
        """Revoke a grant on `agent`, by the id `grant` or `list_grants` gave."""
        self._request("DELETE", f"/api/v2/agents/{_segment(agent)}/grants/{_segment(grant_id)}")

    # --- Credentials outside a run ---

    def stand_ins(self, agent: int | str, credentials: list[str], *, person: str | None = None) -> dict:
        """Stand-ins for work an Agent does outside any run: an owner's Send on a
        card, a mail watch. ``credentials`` must be named by one of the Agent's
        live subagents; ``person`` (default: the first ``person:`` owner of such
        a subagent) must own it. Returns ``{"person", "stand_ins": {name:
        "nst_..."}, "expires_in"}``; a stand-in lasts about five minutes, so ask
        again for each piece of work. Send requests to ``client.gateway_url(host)``."""
        body: dict[str, Any] = {"agent": agent, "credentials": list(credentials)}
        if person:
            body["person"] = person
        resp = self._request("POST", "/api/v2/credentials/stand-ins", json=body)
        return resp.json()["data"]

    def gateway_url(self, host: str, path: str = "") -> str:
        """``<url>/gateway/<host>[/path]``: the base URL for a request with a
        stand-in from ``stand_ins``."""
        host = host.strip().lower()
        if not host or "/" in host or host.startswith("http"):
            raise ValueError(f"gateway_url takes a bare host like 'api.github.com', got {host!r}")
        return f"{self.base_url}/gateway/{host}" + (("/" + path.lstrip("/")) if path else "")

    # --- Agent controls ---

    def pause(self, agent: int | str) -> dict:
        """Pause an Agent (the server's Agent: an app such as "pls", by slug
        or id). Runs under way are cancelled; messages and hook deliveries
        that arrive meanwhile are held, and schedules skip. Returns the
        Agent, with ``paused``."""
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/pause")
        return resp.json()["data"]

    def resume(self, agent: int | str) -> dict:
        """Resume a paused Agent. What was held while it was paused is
        delivered now."""
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/resume")
        return resp.json()["data"]

    def spend(self, agent: int | str) -> dict:
        """This UTC hour's and today's spend for an Agent, against its caps:
        ``{"hourly": {"spent_usd", "cap_usd", "resets_at", "unpriced"},
        "daily": {...}, "paused": bool}``. Dollars are decimal strings;
        ``unpriced`` lists usage on models with no price, which caps don't
        count."""
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/spend")
        return resp.json()["data"]

    def set_spend_caps(
        self,
        agent: int | str,
        *,
        hourly_usd: str | float | None | object = _UNSET,
        daily_usd: str | float | None | object = _UNSET,
    ) -> dict:
        """Cap an Agent's model spend in dollars per UTC hour and day. A cap
        left out is unchanged; ``None`` removes it. Over a cap, the run
        fails ``budget_exceeded`` and the Agent pauses until the window
        ends. Needs a key over every Agent.

            client.set_spend_caps("pls", daily_usd="20")
        """
        caps: dict = {}
        if hourly_usd is not _UNSET:
            caps["hourly_usd"] = None if hourly_usd is None else str(hourly_usd)
        if daily_usd is not _UNSET:
            caps["daily_usd"] = None if daily_usd is None else str(daily_usd)
        resp = self._request("PATCH", f"/api/v2/agents/{_segment(agent)}", json={"spend_caps": caps})
        return resp.json()["data"]

    # --- Run Inspection ---

    def get_run(self, run_id: int) -> RunResponse:
        """Get details of a run."""
        resp = self._request("GET", f"/api/v2/runs/{_segment(run_id)}")
        return _parse_run(resp.json()["data"])

    def list_runs(
        self,
        limit: int = 50,
        status: str | None = None,
        agent_id: int | None = None,
        outcome: str | None = None,
    ) -> list[RunResponse]:
        """List the tenant's runs, most recent first.

        Use it to find runs nobody is holding a handle to — above all the ones
        parked on an ``ask_human`` question, which a client that did not start
        them has no other way to discover:

            for run in client.list_runs(status="waiting"):
                print(run.run_id, run.waiting_for.question)

        ``status`` and ``agent_id`` are sent to the server, which filters
        before applying ``limit``. (A Norns older than the filters ignores
        them, so the page is filtered here as well.)

        ``outcome`` keeps runs whose newest outcome has that label, or
        ``"any"`` (has one) or ``"none"`` (has none).
        """
        params: dict = {"limit": limit}
        if outcome is not None:
            params["outcome"] = outcome
        if status is not None:
            params["status"] = status
        if agent_id is not None:
            params["subagent_id"] = agent_id
        resp = self._request("GET", "/api/v2/runs", params=params)
        runs = [_parse_run(r) for r in resp.json()["data"]]
        if status is not None:
            runs = [r for r in runs if r.status == status]
        if agent_id is not None:
            runs = [r for r in runs if r.agent_id == agent_id]
        return runs

    def retry_run(self, run_id: int) -> int:
        """Retry a run: start a new run from the same user message. Returns
        the new run's id. Raises ``httpx.HTTPStatusError`` with 409 if the run
        is still in progress or its agent is busy or paused, and 422 if the
        run has no user message.

        Example:
            new_id = client.retry_run(42)
            run = client.get_run(new_id)
        """
        resp = self._request("POST", f"/api/v2/runs/{_segment(run_id)}/retry")
        return resp.json()["run_id"]

    def cancel_run(self, run_id: int) -> RunResponse:
        """Cancel a run. Returns the cancelled run. Raises
        ``httpx.HTTPStatusError`` with 409 if the run already finished."""
        resp = self._request("POST", f"/api/v2/runs/{_segment(run_id)}/cancel")
        return _parse_run(resp.json()["data"])

    def run_summary(self, run_id: int) -> dict:
        """A fixed-size account of what the run did (a few KB, however long
        the run). Use it instead of ``get_events()`` when the whole event
        log is more than you need. The server's summary is returned as is."""
        resp = self._request("GET", f"/api/v2/runs/{_segment(run_id)}/summary")
        return resp.json()["data"]

    def fork_run(
        self,
        run_id: int,
        step: int,
        *,
        message: str | None = None,
        system_prompt: str | None = None,
        model: str | None = None,
    ) -> ForkResult:
        """Fork a run at ``step``: a new run that starts from the original's
        history up to that step. ``message`` is appended as a new user turn.
        ``system_prompt`` or ``model`` override the original's and create a
        variant subagent. Returns a ``ForkResult``: ``run_id``, ``agent_id``
        (the subagent it runs under) and the forked ``run``. Raises
        ``httpx.HTTPStatusError`` with 422 if ``step`` is negative or beyond
        the run's last step.

        Example:
            fork = client.fork_run(42, 3, message="Try the other approach")
            print(fork.run_id, fork.agent_id)
        """
        body: dict = {"step": step}
        if message is not None:
            body["message"] = message
        if system_prompt is not None:
            body["system_prompt"] = system_prompt
        if model is not None:
            body["model"] = model
        resp = self._request("POST", f"/api/v2/runs/{_segment(run_id)}/fork", json=body)
        payload = resp.json()
        return ForkResult(
            run_id=payload["run_id"],
            agent_id=payload["subagent_id"],
            run=_parse_run(payload["data"]),
        )

    def reply(self, run_id: int, answer: str) -> None:
        """Answer a run parked on an ``ask_human`` question.

        Sending the agent a normal message with ``send_message()`` does the
        same thing and is usually what a conversational client wants. Use
        ``reply()`` to answer one specific run — for example when an agent has
        several conversations parked at once.

        Example:
            result = client.send_message("support-bot", "Book it", wait=True)
            if result.is_waiting:
                print(result.waiting_for.question)
                client.reply(result.run_id, "yes, go ahead")
        """
        self._request("POST", f"/api/v2/runs/{_segment(run_id)}/reply", json={"answer": answer})

    def record_outcome(
        self,
        run_id: int,
        label: str,
        *,
        score: float | None = None,
        text: str | None = None,
        key: str | None = None,
    ) -> dict:
        """Record how a run turned out, any time after it: a short ``label``
        (``"good"``, ``"performed"``), an optional ``score`` (higher is
        better) and note. A ``key`` the run already has is not recorded
        twice. The agent's history tools see outcomes, so it can look up
        what worked.

        Example:
            client.record_outcome(run_id, "performed", score=4.5, text="214 likes", key=f"post-{post_id}")
        """
        body: dict = {"label": label}
        if score is not None:
            body["score"] = score
        if text is not None:
            body["text"] = text
        if key is not None:
            body["key"] = key
        resp = self._request("POST", f"/api/v2/runs/{_segment(run_id)}/outcomes", json=body)
        return resp.json()["data"]

    def list_outcomes(self, run_id: int) -> list[dict]:
        """A run's outcomes, oldest first."""
        resp = self._request("GET", f"/api/v2/runs/{_segment(run_id)}/outcomes")
        return resp.json()["data"]

    # --- Goals ---

    def create_goal(
        self,
        agent: str,
        subagent: str,
        title: str,
        target: str,
        *,
        done_when: list[str] | None = None,
        metric: dict | None = None,
        deadline: str | None = None,
        budget_usd: float | None = None,
        status_note: str | None = None,
        milestones: list[dict] | None = None,
        fresh_runs: bool | None = None,
        checker: str | None = None,
        review_cron: str | None = None,
        review_timezone: str | None = None,
        public: bool | None = None,
        public_tools: list[str] | None = None,
    ) -> dict:
        """Give a subagent a goal to work toward over many runs. While it is
        active, every run of that subagent carries it in its prompt and may
        update its status note, record the ``metric`` and complete
        ``milestones`` (``[{"title", "check", "due_at"}]``). ``metric`` is
        ``{"name", "unit", "target", "direction": "up" | "down"}``. One open
        goal per subagent.

        ``fresh_runs`` (default on) starts each scheduled run in a new
        conversation. ``checker`` names a subagent that grades each
        milestone's evidence; a milestone with ``"needs_approval": True``
        waits for a person (``decide_milestone``). ``review_cron`` and
        ``review_timezone`` schedule a review run. ``public`` gives the goal
        a read-only page at ``public_path``; ``public_tools`` lists the tools
        whose arguments and results that page shows.

        Example:
            client.create_goal(
                "goodhype", "growth-daily", "Reach 1,000 followers",
                "The account has 1,000 followers in 30 days.",
                metric={"name": "followers", "target": 1000},
                deadline="2027-01-15T00:00:00Z", budget_usd=150,
                milestones=[{"title": "First 100", "check": "followers >= 100"}],
            )
        """
        body: dict = {"subagent": subagent, "title": title, "target": target}
        optional = {
            "done_when": done_when,
            "metric": metric,
            "deadline": deadline,
            "budget_usd": budget_usd,
            "status_note": status_note,
            "milestones": milestones,
            "fresh_runs": fresh_runs,
            "checker": checker,
            "review_cron": review_cron,
            "review_timezone": review_timezone,
            "public": public,
            "public_tools": public_tools,
        }
        body.update({k: v for k, v in optional.items() if v is not None})
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/goals", json=body)
        return resp.json()["data"]

    def list_goals(self, agent: str, *, status: str | None = None) -> list[dict]:
        """The Agent's goals, newest first; ``status`` filters (comma-separated for several)."""
        params = {"status": status} if status else None
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/goals", params=params)
        return resp.json()["data"]

    def get_goal(self, agent: str, goal_id: int) -> dict:
        """One goal in full: milestones, status note, metric readings, spend and recent changes."""
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/goals/{_segment(goal_id)}")
        return resp.json()["data"]

    def update_goal(self, agent: str, goal_id: int, **changes) -> dict:
        """Change a goal as a person: any field, ``status`` (``"paused"``,
        ``"active"``, ``"abandoned"``, ``"done"``), ``add_milestones`` or
        ``drop_milestones`` (ids), ``checker`` (``""`` removes it),
        ``review_cron``, ``public`` (``False`` turns the page off and kills
        its link) and ``public_tools``."""
        resp = self._request("PATCH", f"/api/v2/agents/{_segment(agent)}/goals/{_segment(goal_id)}", json=changes)
        return resp.json()["data"]

    def decide_milestone(self, agent: str, goal_id: int, milestone_id: int, approve: bool, *, note: str | None = None) -> dict:
        """Approve a milestone awaiting a person, or send it back with a note."""
        body: dict = {"approve": approve}
        if note is not None:
            body["note"] = note
        path = f"/api/v2/agents/{_segment(agent)}/goals/{_segment(goal_id)}/milestones/{_segment(milestone_id)}/decide"
        resp = self._request("POST", path, json=body)
        return resp.json()["data"]

    def goal_entries(self, agent: str, goal_id: int, *, kind: str | None = None, limit: int | None = None) -> list[dict]:
        """A goal's log, newest first: notes, metric readings, milestones, status changes."""
        params = {k: v for k, v in {"kind": kind, "limit": limit}.items() if v is not None} or None
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/goals/{_segment(goal_id)}/entries", params=params)
        return resp.json()["data"]

    def get_events(self, run_id: int) -> list[EventResponse]:
        """Get the event log for a run."""
        resp = self._request("GET", f"/api/v2/runs/{_segment(run_id)}/events")
        return [
            EventResponse(
                id=e["id"],
                sequence=e["sequence"],
                event_type=e["event_type"],
                payload=e.get("payload", {}),
                source=e.get("source", ""),
                inserted_at=e["inserted_at"],
            )
            for e in resp.json()["data"]
        ]

    # --- Conversations ---

    def list_conversations(self, agent: int | str) -> list[ConversationResponse]:
        """List conversations for an agent."""
        agent_id = self._resolve_agent_id(agent)
        resp = self._request("GET", f"/api/v2/subagents/{_segment(agent_id)}/conversations")
        return [
            ConversationResponse(
                id=c["id"],
                agent_id=c["subagent_id"],
                key=c["key"],
                message_count=c.get("message_count", 0),
                token_estimate=c.get("token_estimate", 0),
            )
            for c in resp.json()["data"]
        ]

    def get_conversation(self, agent: int | str, key: str) -> ConversationResponse:
        """Get a specific conversation by key."""
        agent_id = self._resolve_agent_id(agent)
        resp = self._request("GET", f"/api/v2/subagents/{_segment(agent_id)}/conversations/{_segment(key)}")
        c = resp.json()["data"]
        return ConversationResponse(
            id=c["id"],
            agent_id=c["subagent_id"],
            key=c["key"],
            message_count=c.get("message_count", 0),
            token_estimate=c.get("token_estimate", 0),
        )

    def delete_conversation(self, agent: int | str, key: str) -> None:
        """Delete a conversation (reset)."""
        agent_id = self._resolve_agent_id(agent)
        self._request("DELETE", f"/api/v2/subagents/{_segment(agent_id)}/conversations/{_segment(key)}")

    # --- Streaming ---

    def stream(
        self,
        agent: int | str,
        content: str,
        *,
        conversation_key: str | None = None,
        timeout: float = 120,
    ) -> Generator[StreamEvent, None, None]:
        """Send a message and stream events as they happen.

        Yields StreamEvent objects until the run completes or errors.
        """
        agent_id = self._resolve_agent_id(agent)

        # Send the message first (fire-and-forget)
        body: dict[str, Any] = {"content": content}
        if conversation_key is not None:
            body["conversation_key"] = conversation_key
        resp = self._request("POST", f"/api/v2/subagents/{_segment(agent_id)}/messages", json=body)
        run_id = resp.json()["run_id"]

        # Stream via WebSocket
        yield from _stream_events(self._ws_url, self.api_key, agent_id, run_id, timeout)

    # --- Subagent lifecycle ---

    def delete_subagent(self, subagent_id: int, *, force: bool = False) -> None:
        """Archive a subagent. Its runs stay.

        The server refuses (409, an ``httpx.HTTPStatusError``) while the
        subagent has an active run; ``force=True`` archives it anyway.
        """
        params = {"force": "true"} if force else None
        self._request("DELETE", f"/api/v2/subagents/{_segment(subagent_id)}", params=params)

    def restore_subagent(self, subagent_id: int) -> dict:
        """Bring an archived subagent back and return it.

        409 if its name is taken or its agent is archived, 404 if not found.
        """
        resp = self._request("POST", f"/api/v2/subagents/{_segment(subagent_id)}/restore")
        return resp.json()["data"]

    def get_subagent_status(self, subagent_id: int) -> dict:
        """The subagent's running process state, or
        ``{"status": "stopped", "subagent_id": id}`` when it is not running."""
        resp = self._request("GET", f"/api/v2/subagents/{_segment(subagent_id)}/status")
        return resp.json()["data"]

    def list_subagent_runs(self, subagent_id: int) -> list[RunResponse]:
        """List one subagent's runs. The server has no filters or paging."""
        resp = self._request("GET", f"/api/v2/subagents/{_segment(subagent_id)}/runs")
        return [_parse_run(r) for r in resp.json()["data"]]


    # --- Agents API: /api/v2/agents ---
    # The Agent itself (not a subagent). list_agents and get_agent above read
    # /api/v2/subagents, so these are named *_agent_records / get_agent_record.

    def list_agent_records(self, *, archived: bool = False) -> list[dict]:
        """The Agents this key can see; `archived=True` lists the archived ones."""
        params = {"archived": "true"} if archived else None
        resp = self._request("GET", "/api/v2/agents", params=params)
        return resp.json()["data"]

    def create_agent(
        self,
        *,
        name: str | None = None,
        slug: str | None = None,
        workers: str | None = None,
        definition_owner: str | None = None,
    ) -> dict:
        """Create an Agent. Only the fields given are sent."""
        given = {"name": name, "slug": slug, "workers": workers, "definition_owner": definition_owner}
        body = {k: v for k, v in given.items() if v is not None}
        resp = self._request("POST", "/api/v2/agents", json=body)
        return resp.json()["data"]

    def get_agent_record(self, agent: int | str) -> dict:
        """An Agent by id or slug, with its `subagents`."""
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}")
        return resp.json()["data"]

    def delete_agent(self, agent: int | str, *, force: bool = False) -> None:
        """Delete an Agent, or archive it if it ever held a subagent.
        `force=True` archives even with a subagent run under way."""
        params = {"force": "true"} if force else None
        self._request("DELETE", f"/api/v2/agents/{_segment(agent)}", params=params)

    def restore_agent(self, agent: int | str) -> dict:
        """Restore an archived Agent and the subagents archived with it. The
        Agent, plus `restored` and `skipped`."""
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/restore")
        return resp.json()["data"]

    def get_agent_definition(self, agent: int | str) -> dict:
        """The Agent's latest definition version: `number`, `diff`, `summary`,
        `inserted_at` and `definition`."""
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/definition")
        return resp.json()["data"]

    def list_agent_versions(self, agent: int | str) -> list[dict]:
        """The Agent's definition versions: `number`, `diff`, `summary`,
        `inserted_at` each."""
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/versions")
        return resp.json()["data"]

    # --- end Agents API ---

    # --- Tools ---

    def list_tools(self) -> dict:
        """The tools a subagent in this account can call right now.

        Returns the whole response body, ``{"data": [tool, ...], "meta": {...}}``,
        not just the list: ``meta`` says how many workers are connected and
        whether an LLM worker is available, which is what explains an empty
        ``data`` (worker tools exist only while their worker is connected).

        Example:
            tools = client.list_tools()
            for tool in tools["data"]:
                print(tool["name"])
            print(tools["meta"])
        """
        resp = self._request("GET", "/api/v2/tools")
        return resp.json()

    def tools_health(self, *, days: int | None = None, subagent_id: int | None = None) -> dict:
        """Per-tool health over a window: calls, failures, latency, result
        size and the tokens results add to context.

        ``days`` is the window (the server defaults to 7 and caps it at 90);
        ``subagent_id`` narrows it to one subagent. Only what is given is sent.
        Returns the whole response body, ``{"data": [row, ...], "meta": {"days": N}}``,
        so the window the server actually used is not lost.
        """
        params: dict = {}
        if days is not None:
            params["days"] = days
        if subagent_id is not None:
            params["subagent_id"] = subagent_id
        resp = self._request("GET", "/api/v2/tools/health", params=params or None)
        return resp.json()

    # --- end Tools ---

    # --- Run webhooks ---
    # The server POSTs run events (run.waiting, run.completed, run.failed,
    # run.superseded) to your URL.

    def create_run_webhook(
        self,
        url: str,
        *,
        events: list[str] | None = None,
        enabled: bool | None = None,
        agent: int | str | None = None,
    ) -> dict:
        """Create a run webhook and return it.

        ``url`` must be http(s). ``events`` is a subset of ``run.waiting``,
        ``run.completed``, ``run.failed`` and ``run.superseded``; ``agent`` is
        an agent id or slug (a key over all agents may leave it out, and the
        webhook then hears every agent). Only the fields given are sent.

        The server generates the signing secret. It is in the returned dict
        (``"secret"``) in this response only and is never shown again, so
        store it now. The client cannot choose one.
        """
        body: dict = {"url": url}
        if events is not None:
            body["events"] = events
        if enabled is not None:
            body["enabled"] = enabled
        if agent is not None:
            body["agent"] = agent
        resp = self._request("POST", "/api/v2/run_webhooks", json=body)
        return resp.json()["data"]

    def list_run_webhooks(self) -> list[dict]:
        """The run webhooks this key can see. The server takes no filters."""
        resp = self._request("GET", "/api/v2/run_webhooks")
        return resp.json()["data"]

    def get_run_webhook(self, webhook_id: int | str) -> dict:
        """One run webhook (without its secret)."""
        resp = self._request("GET", f"/api/v2/run_webhooks/{_segment(webhook_id)}")
        return resp.json()["data"]

    def update_run_webhook(
        self,
        webhook_id: int | str,
        *,
        url: str | None = None,
        events: list[str] | None = None,
        enabled: bool | None = None,
    ) -> dict:
        """Change a run webhook and return it. Only ``url``, ``events`` and
        ``enabled`` can change; only the ones given are sent, so
        ``enabled=False`` disables it. The secret and the agent are fixed."""
        body: dict = {}
        if url is not None:
            body["url"] = url
        if events is not None:
            body["events"] = events
        if enabled is not None:
            body["enabled"] = enabled
        resp = self._request("PATCH", f"/api/v2/run_webhooks/{_segment(webhook_id)}", json=body)
        return resp.json()["data"]

    def delete_run_webhook(self, webhook_id: int | str) -> None:
        """Delete a run webhook."""
        self._request("DELETE", f"/api/v2/run_webhooks/{_segment(webhook_id)}")

    def test_run_webhook(self, webhook_id: int | str) -> dict:
        """Deliver a sample ``run.test`` event to the webhook now and report
        what happened. Returns the result dict, one of:

        - ``{"status": "delivered"}``
        - ``{"status": "rejected", "http_status": 500}`` (the receiver answered non-2xx)
        - ``{"status": "unreachable", "error": "..."}``

        The server answers the last two with HTTP 502, but that body *is* the
        result of the test, so it is returned, not raised. Other errors (401,
        404, ...) raise ``httpx.HTTPStatusError``.
        """
        resp = self._client.request("POST", f"/api/v2/run_webhooks/{_segment(webhook_id)}/test")
        if resp.status_code == 502:
            try:
                data = resp.json()["data"]
            except (ValueError, KeyError, TypeError):
                data = None
            if isinstance(data, dict) and "status" in data:
                return data
        resp.raise_for_status()
        return resp.json()["data"]

    # --- end Run webhooks ---

    # --- Connectors ---

    def list_connectors(self) -> list[dict]:
        """The connector kinds a connection can be made from."""
        resp = self._request("GET", "/api/v2/connectors")
        return resp.json()["data"]

    # --- end Connectors ---

    # --- Connections ---

    def create_connection(
        self,
        name: str,
        connector: str,
        *,
        config: dict | None = None,
        enabled: bool | None = None,
        hosted: bool | None = None,
        secrets: dict[str, str] | None = None,
        agent: int | str | None = None,
    ) -> dict:
        """Create a connection and return it. Only the fields given are sent;
        the server validates them.

        ``secrets`` maps lowercase names to strings and is write-only: it is
        never returned. ``agent`` is an agent id or slug; a key over all
        agents may leave it out, and any agent may then use the connection.
        """
        body: dict = {"name": name, "connector": connector}
        if config is not None:
            body["config"] = config
        if enabled is not None:
            body["enabled"] = enabled
        if hosted is not None:
            body["hosted"] = hosted
        if secrets is not None:
            body["secrets"] = secrets
        if agent is not None:
            body["agent"] = agent
        resp = self._request("POST", "/api/v2/connections", json=body)
        return resp.json()["data"]

    def list_connections(self) -> list[dict]:
        """The connections this key can see. The server takes no filters."""
        resp = self._request("GET", "/api/v2/connections")
        return resp.json()["data"]

    def get_connection(self, connection_id: int | str) -> dict:
        """One connection, with its ``bindings``."""
        resp = self._request("GET", f"/api/v2/connections/{_segment(connection_id)}")
        return resp.json()["data"]

    def update_connection(
        self,
        connection_id: int | str,
        *,
        name: str | None = None,
        config: dict | None = None,
        enabled: bool | None = None,
        hosted: bool | None = None,
        secrets: dict[str, str] | None = None,
        agent: int | str | None | object = _UNSET,
    ) -> dict:
        """Change a connection and return it. Only the fields given are sent,
        so ``enabled=False`` disables it.

        ``agent`` decides who may use the connection, so leaving it out
        (the default) is different from passing a value: the server changes
        the agent whenever the key is present. Pass an agent id or slug to
        restrict the connection to that agent; pass ``""`` or ``None`` to open
        it to any agent (allowed only for a key over all agents).
        """
        body: dict = {}
        if name is not None:
            body["name"] = name
        if config is not None:
            body["config"] = config
        if enabled is not None:
            body["enabled"] = enabled
        if hosted is not None:
            body["hosted"] = hosted
        if secrets is not None:
            body["secrets"] = secrets
        if agent is not _UNSET:
            body["agent"] = agent
        resp = self._request("PATCH", f"/api/v2/connections/{_segment(connection_id)}", json=body)
        return resp.json()["data"]

    def delete_connection(self, connection_id: int | str) -> None:
        """Delete a connection."""
        self._request("DELETE", f"/api/v2/connections/{_segment(connection_id)}")

    def list_connection_messages(self, connection_id: int | str, limit: int | None = None) -> list[dict]:
        """Recent messages through a connection. ``limit`` is sent only when
        given; the server defaults to 50 and clamps it to 1..200."""
        params = {"limit": limit} if limit is not None else None
        resp = self._request("GET", f"/api/v2/connections/{_segment(connection_id)}/messages", params=params)
        return resp.json()["data"]

    def create_connection_route(
        self,
        connection_id: int | str,
        subagent: str,
        agent: int | str | None = None,
        match: dict | None = None,
        conversation: str | None = None,
    ) -> dict:
        """Route a connection's messages to a subagent and return the route.

        ``subagent`` is the subagent's name; ``agent`` is its agent's id or
        slug; ``match`` and ``conversation`` are sent only when given. Raises
        ``httpx.HTTPStatusError`` on 404 (no such connection) and 422 (the
        server's validation errors are in the response body).
        """
        body: dict = {"subagent": subagent}
        if agent is not None:
            body["agent"] = agent
        if match is not None:
            body["match"] = match
        if conversation is not None:
            body["conversation"] = conversation
        resp = self._request("POST", f"/api/v2/connections/{_segment(connection_id)}/routes", json=body)
        return resp.json()["data"]

    def delete_connection_route(self, connection_id: int | str, route_id: int | str) -> None:
        """Delete a route from a connection."""
        self._request(
            "DELETE", f"/api/v2/connections/{_segment(connection_id)}/routes/{_segment(route_id)}"
        )

    # --- end Connections ---


    # --- OAuth providers ---
    # An OAuth app an account registers once per service, so people can sign
    # their own accounts in from a conversation.

    def create_oauth_provider(
        self,
        name: str | None = None,
        *,
        preset: str | None = None,
        authorize_url: str | None = None,
        token_url: str | None = None,
        userinfo_url: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        scopes: list[str] | None = None,
        auth_params: dict[str, str] | None = None,
        agent: int | str | None = None,
    ) -> dict:
        """Register an OAuth app and return it. Only the fields given are
        sent; the server validates them.

        ``preset`` names a built-in service (the server lists the valid ones
        in its 422) and fills in the URLs and scopes left out; without one,
        ``authorize_url``, ``token_url`` and ``client_id`` are required. URLs
        must be https. ``name`` is lowercase letters, digits, ``-`` and ``_``
        and defaults to ``preset`` on the server. ``scopes`` is a list of
        strings and ``auth_params`` a dict of extra authorize-URL parameters.

        ``client_secret`` is write-only: it is never returned, only
        ``client_secret_set``. ``agent`` is an agent id or slug; a key over
        all agents may leave it out, and every agent may then use the app.
        """
        body: dict = {}
        if name is not None:
            body["name"] = name
        if preset is not None:
            body["preset"] = preset
        if authorize_url is not None:
            body["authorize_url"] = authorize_url
        if token_url is not None:
            body["token_url"] = token_url
        if userinfo_url is not None:
            body["userinfo_url"] = userinfo_url
        if client_id is not None:
            body["client_id"] = client_id
        if client_secret is not None:
            body["client_secret"] = client_secret
        if scopes is not None:
            body["scopes"] = scopes
        if auth_params is not None:
            body["auth_params"] = auth_params
        if agent is not None:
            body["agent"] = agent
        resp = self._request("POST", "/api/v2/oauth/providers", json=body)
        return resp.json()["data"]

    def list_oauth_providers(self) -> list[dict]:
        """The OAuth apps this key can see. The server takes no filters."""
        resp = self._request("GET", "/api/v2/oauth/providers")
        return resp.json()["data"]

    def get_oauth_provider(self, provider_id: int | str) -> dict:
        """One OAuth app. ``client_secret_set`` says whether a secret is
        stored; the secret itself is never returned."""
        resp = self._request("GET", f"/api/v2/oauth/providers/{_segment(provider_id)}")
        return resp.json()["data"]

    def update_oauth_provider(
        self,
        provider_id: int | str,
        *,
        name: str | None = None,
        authorize_url: str | None = None,
        token_url: str | None = None,
        userinfo_url: str | None | object = _UNSET,
        client_id: str | None = None,
        client_secret: str | None = None,
        scopes: list[str] | None = None,
        auth_params: dict[str, str] | None = None,
    ) -> dict:
        """Change an OAuth app and return it. Only the fields given are sent.
        The preset and the agent cannot be changed.

        ``userinfo_url`` is the one optional URL: leaving it out (the
        default) keeps it, passing a URL sets it, and passing ``None`` sends
        null to clear it (a preset's own value is filled in again). The
        others are required on the server, so ``None`` just leaves them
        alone; to clear ``scopes`` or ``auth_params`` send ``[]`` or ``{}``.
        ``client_secret`` is write-only and rotates the stored one.
        """
        body: dict = {}
        if name is not None:
            body["name"] = name
        if authorize_url is not None:
            body["authorize_url"] = authorize_url
        if token_url is not None:
            body["token_url"] = token_url
        if userinfo_url is not _UNSET:
            body["userinfo_url"] = userinfo_url
        if client_id is not None:
            body["client_id"] = client_id
        if client_secret is not None:
            body["client_secret"] = client_secret
        if scopes is not None:
            body["scopes"] = scopes
        if auth_params is not None:
            body["auth_params"] = auth_params
        resp = self._request("PATCH", f"/api/v2/oauth/providers/{_segment(provider_id)}", json=body)
        return resp.json()["data"]

    def delete_oauth_provider(self, provider_id: int | str) -> None:
        """Delete an OAuth app."""
        self._request("DELETE", f"/api/v2/oauth/providers/{_segment(provider_id)}")

    # --- end OAuth providers ---

    # --- OAuth grants ---
    # What people signed in with an OAuth app.

    def list_oauth_grants(self) -> list[dict]:
        """The grants people made with this key's OAuth apps. The server
        takes no filters."""
        resp = self._request("GET", "/api/v2/oauth/grants")
        return resp.json()["data"]

    def delete_oauth_grant(self, grant_id: int | str) -> None:
        """Revoke a grant."""
        self._request("DELETE", f"/api/v2/oauth/grants/{_segment(grant_id)}")

    # --- end OAuth grants ---

    # --- Credentials ---
    # Secrets tools use through the gateway without seeing them.

    def create_credential(
        self,
        name: str,
        *,
        hosts: list[str] | None = None,
        oauth_provider: str | None = None,
        kind: str | None = None,
        app_id: str | None = None,
        secret: str | None = None,
        agent: int | str | None = None,
    ) -> dict:
        """Create a credential and return it. Only the fields given are sent;
        the server validates them.

        ``name`` is lowercase letters, digits, ``-`` and ``_``. ``hosts`` are
        the only hosts the secret is ever sent to; at least one is required
        (a ``github_app`` defaults to ``api.github.com``, its only allowed
        host). ``kind`` is ``"secret"`` (the default) or ``"github_app"``,
        where ``secret`` is the app's private key and ``app_id`` its id.
        ``oauth_provider`` names an OAuth app (see ``create_oauth_provider``)
        to use the caller's own token instead of a stored secret; otherwise
        ``secret`` is required.

        ``secret`` is write-only: it is never returned, only ``secret_set``.
        ``agent`` is an agent id or slug; a key over all agents may leave it
        out, and any agent may then use the credential.
        """
        body: dict = {"name": name}
        if hosts is not None:
            body["hosts"] = hosts
        if oauth_provider is not None:
            body["oauth_provider"] = oauth_provider
        if kind is not None:
            body["kind"] = kind
        if app_id is not None:
            body["app_id"] = app_id
        if secret is not None:
            body["secret"] = secret
        if agent is not None:
            body["agent"] = agent
        resp = self._request("POST", "/api/v2/credentials", json=body)
        return resp.json()["data"]

    def list_credentials(self) -> list[dict]:
        """The credentials this key can see, without their secrets. The
        server takes no filters."""
        resp = self._request("GET", "/api/v2/credentials")
        return resp.json()["data"]

    def get_credential(self, credential_id: int | str) -> dict:
        """One credential. ``secret_set`` says whether a secret is stored;
        the secret itself is never returned."""
        resp = self._request("GET", f"/api/v2/credentials/{_segment(credential_id)}")
        return resp.json()["data"]

    def update_credential(
        self,
        credential_id: int | str,
        *,
        hosts: list[str] | None = None,
        app_id: str | None = None,
        secret: str | None = None,
    ) -> dict:
        """Change a credential's ``hosts`` or ``app_id``, or rotate its
        ``secret`` (write-only, never returned), and return it. Only the
        fields given are sent. Nothing here can be cleared: the server keeps
        the stored value when ``app_id`` is null or empty, and ``hosts``
        must stay non-empty.
        """
        body: dict = {}
        if hosts is not None:
            body["hosts"] = hosts
        if app_id is not None:
            body["app_id"] = app_id
        if secret is not None:
            body["secret"] = secret
        resp = self._request("PATCH", f"/api/v2/credentials/{_segment(credential_id)}", json=body)
        return resp.json()["data"]

    def delete_credential(self, credential_id: int | str) -> None:
        """Delete a credential; every stand-in for it stops working."""
        self._request("DELETE", f"/api/v2/credentials/{_segment(credential_id)}")

    # --- end Credentials ---

    # --- Triggers ---
    # A trigger starts a run of a subagent on a schedule (``kind="schedule"``),
    # when an event arrives (``"event"``), or once at a set time (``"once"``).

    def create_trigger(
        self,
        subagent_id: int | str,
        name: str,
        message: str,
        *,
        kind: str | None = None,
        cron: str | None = None,
        timezone: str | None = None,
        event: str | None = None,
        event_filter: dict | None = None,
        conversation_key: str | None = None,
        enabled: bool | None = None,
        fire_at: str | None = None,
        post_to: dict | None = None,
    ) -> dict:
        """Create a trigger and return it. Only the fields given are sent;
        the server validates them and raises ``httpx.HTTPStatusError`` (422)
        when they do not fit the ``kind``.

        ``kind`` is ``"schedule"`` (the server default), ``"event"`` or
        ``"once"``. A schedule needs ``cron`` (five fields, or an alias such
        as ``@daily``) and uses ``timezone`` (IANA name, default
        ``Etc/UTC``). An event trigger needs ``event``, a lowercase name
        matching ``[a-z0-9][a-z0-9_.:-]{0,99}``; ``event_filter`` maps
        top-level payload keys to a string, number, bool or null that must
        match. A one-off trigger needs ``fire_at``, an ISO 8601 datetime.
        ``message`` is what the run is started with; ``conversation_key``
        picks the conversation it joins. ``post_to`` says where each run
        posts its answer: ``{"connection": id_or_name, "chat": chat_id_or_name}``.
        """
        body: dict = {"subagent_id": subagent_id, "name": name, "message": message}
        if kind is not None:
            body["kind"] = kind
        if cron is not None:
            body["cron"] = cron
        if timezone is not None:
            body["timezone"] = timezone
        if event is not None:
            body["event"] = event
        if event_filter is not None:
            body["event_filter"] = event_filter
        if conversation_key is not None:
            body["conversation_key"] = conversation_key
        if enabled is not None:
            body["enabled"] = enabled
        if fire_at is not None:
            body["fire_at"] = fire_at
        if post_to is not None:
            body["post_to"] = post_to
        resp = self._request("POST", "/api/v2/triggers", json=body)
        return resp.json()["data"]

    def list_triggers(self, subagent_id: int | str | None = None) -> list[dict]:
        """The triggers this key can see. ``subagent_id`` is sent only when
        given, to list one subagent's triggers."""
        params = {"subagent_id": subagent_id} if subagent_id is not None else None
        resp = self._request("GET", "/api/v2/triggers", params=params)
        return resp.json()["data"]

    def get_trigger(self, trigger_id: int | str) -> dict:
        """One trigger."""
        resp = self._request("GET", f"/api/v2/triggers/{_segment(trigger_id)}")
        return resp.json()["data"]

    def update_trigger(
        self,
        trigger_id: int | str,
        *,
        name: str | None = None,
        kind: str | None = None,
        cron: str | None | object = _UNSET,
        timezone: str | None = None,
        event: str | None | object = _UNSET,
        event_filter: dict | None = None,
        message: str | None = None,
        conversation_key: str | None | object = _UNSET,
        enabled: bool | None = None,
        fire_at: str | None | object = _UNSET,
        post_to: dict | None | object = _UNSET,
    ) -> dict:
        """Change a trigger and return it. Only the fields given are sent,
        so ``enabled=False`` disables it. The subagent cannot change.

        ``cron``, ``event``, ``conversation_key``, ``fire_at`` and ``post_to``
        can be cleared, so leaving one out (the default) keeps it, while
        passing ``None`` sends null: ``post_to=None`` stops runs posting
        their answer anywhere. The server validates the whole trigger on
        every update, so the fields the ``kind`` needs must be set (a 422
        raises ``httpx.HTTPStatusError``).
        """
        body: dict = {}
        if name is not None:
            body["name"] = name
        if kind is not None:
            body["kind"] = kind
        if cron is not _UNSET:
            body["cron"] = cron
        if timezone is not None:
            body["timezone"] = timezone
        if event is not _UNSET:
            body["event"] = event
        if event_filter is not None:
            body["event_filter"] = event_filter
        if message is not None:
            body["message"] = message
        if conversation_key is not _UNSET:
            body["conversation_key"] = conversation_key
        if enabled is not None:
            body["enabled"] = enabled
        if fire_at is not _UNSET:
            body["fire_at"] = fire_at
        if post_to is not _UNSET:
            body["post_to"] = post_to
        resp = self._request("PATCH", f"/api/v2/triggers/{_segment(trigger_id)}", json=body)
        return resp.json()["data"]

    def delete_trigger(self, trigger_id: int | str) -> None:
        """Delete a trigger."""
        self._request("DELETE", f"/api/v2/triggers/{_segment(trigger_id)}")

    def fire_trigger(self, trigger_id: int | str) -> dict:
        """Fire a trigger now, outside its schedule, and return the server's
        answer: ``{"status": "accepted", "run_id": 42}``. This is the whole
        body, not under ``data``. It does not use up the next scheduled
        firing. When the agent is busy the server answers 409
        (``{"error": "agent is busy"}``), which raises
        ``httpx.HTTPStatusError``.
        """
        resp = self._request("POST", f"/api/v2/triggers/{_segment(trigger_id)}/fire")
        return resp.json()

    # --- end Triggers ---

    # --- Events ---

    def send_event(self, event: str, payload: dict | None = None) -> dict:
        """Publish an event to the account's event triggers and return the
        server's answer (the whole body, not under ``data``):
        ``{"status": "accepted", "event": name, "event_id": id, "fired": [...],
        "queued": [...], "skipped": [...]}``. ``fired`` are the triggers that
        started a run; ``queued`` are ones whose conversation was busy (or
        whose Agent or goal is paused): their delivery waits and is retried;
        ``skipped`` are ones that matched but will not run. An event nobody
        subscribed to is accepted with the lists empty. Every event is logged:
        see :meth:`list_events`.

        ``event`` is a lowercase name (``[a-z0-9][a-z0-9_.:-]{0,99}``).
        ``payload`` must be a JSON object and is sent only when given. A
        malformed name or payload is a 422 and raises
        ``httpx.HTTPStatusError``.
        """
        body: dict = {"event": event}
        if payload is not None:
            body["payload"] = payload
        resp = self._request("POST", "/api/v2/events", json=body)
        return resp.json()

    def list_events(self, event: str | None = None, limit: int | None = None) -> list[dict]:
        """The latest events, newest first: ones agents published (with the
        ``publish`` built-in), Norns's own (``goal.report``) and ones sent
        with :meth:`send_event`. Each has ``id``, ``event``, ``payload``,
        ``source`` (``agent``, ``core`` or ``api``), ``agent`` (the
        publisher's slug), ``run_id``, ``at`` and ``deliveries`` (one per
        trigger reached: ``trigger_id``, ``status`` ``delivered``,
        ``pending``, ``failed`` or ``dropped``, ``run_id``, ``attempts``,
        ``error``). ``event`` keeps one name; ``limit`` is capped at 200 by
        the server (default 50). A key scoped to some Agents sees their
        events and the deliveries to their triggers.
        """
        params: dict = {}
        if event is not None:
            params["event"] = event
        if limit is not None:
            params["limit"] = limit
        resp = self._request("GET", "/api/v2/events", params=params or None)
        return resp.json()["data"]

    # --- end Events ---

    # --- Hooks ---
    # An inbound webhook: an outside service POSTs to the hook's URL and the
    # server starts a run. (Sending to that URL is not part of this client.)

    def create_hook(
        self,
        subagent_id: int | str,
        name: str,
        *,
        message_path: str | None = None,
        conversation_key_path: str | None = None,
        signature_type: str | None = None,
        signing_secret: str | None = None,
        enabled: bool | None = None,
    ) -> dict:
        """Create a hook and return it. Only the fields given are sent; the
        server validates them.

        ``message_path`` and ``conversation_key_path`` say where in the
        incoming JSON to read the run's message and conversation key.
        ``signature_type`` is ``"none"`` (the server default), ``"github"``,
        ``"stripe"`` or ``"slack"``; anything but ``"none"`` needs
        ``signing_secret``, which is write-only and never returned.

        The server generates the hook's ``token`` and the returned dict
        carries it, with ``path``; the client cannot choose one.
        """
        body: dict = {"subagent_id": subagent_id, "name": name}
        if message_path is not None:
            body["message_path"] = message_path
        if conversation_key_path is not None:
            body["conversation_key_path"] = conversation_key_path
        if signature_type is not None:
            body["signature_type"] = signature_type
        if signing_secret is not None:
            body["signing_secret"] = signing_secret
        if enabled is not None:
            body["enabled"] = enabled
        resp = self._request("POST", "/api/v2/hooks", json=body)
        return resp.json()["data"]

    def list_hooks(self) -> list[dict]:
        """The hooks this key can see. The server takes no filters."""
        resp = self._request("GET", "/api/v2/hooks")
        return resp.json()["data"]

    def get_hook(self, hook_id: int | str) -> dict:
        """One hook, with its ``token`` and ``path`` (never the signing secret)."""
        resp = self._request("GET", f"/api/v2/hooks/{_segment(hook_id)}")
        return resp.json()["data"]

    def update_hook(
        self,
        hook_id: int | str,
        *,
        name: str | None = None,
        message_path: str | None | object = _UNSET,
        conversation_key_path: str | None | object = _UNSET,
        signature_type: str | None = None,
        signing_secret: str | None = None,
        enabled: bool | None = None,
    ) -> dict:
        """Change a hook and return it. Only the fields given are sent, so
        ``enabled=False`` disables it. The subagent and the token are fixed.

        ``message_path`` and ``conversation_key_path`` can be cleared, so
        leaving one out (the default) keeps it, while passing ``None`` sends
        null. ``signing_secret`` is write-only: pass one to rotate it.
        """
        body: dict = {}
        if name is not None:
            body["name"] = name
        if message_path is not _UNSET:
            body["message_path"] = message_path
        if conversation_key_path is not _UNSET:
            body["conversation_key_path"] = conversation_key_path
        if signature_type is not None:
            body["signature_type"] = signature_type
        if signing_secret is not None:
            body["signing_secret"] = signing_secret
        if enabled is not None:
            body["enabled"] = enabled
        resp = self._request("PATCH", f"/api/v2/hooks/{_segment(hook_id)}", json=body)
        return resp.json()["data"]

    def delete_hook(self, hook_id: int | str) -> None:
        """Delete a hook; its URL stops working."""
        self._request("DELETE", f"/api/v2/hooks/{_segment(hook_id)}")

    # --- end Hooks ---

    # --- Sessions ---
    # A session is a conversation across subagents; its id is the
    # conversation id. A key limited to some agents sees only the sessions of
    # those agents; any other session is a 404.

    def list_sessions(
        self,
        limit: int | None = None,
        archived: bool | None = None,
        subagents: bool | None = None,
    ) -> list[dict]:
        """The sessions this key can see, newest-updated first. There is no
        paging.

        Each parameter is sent only when given. ``limit`` defaults to 100 on
        the server and is capped at 500. ``archived=True`` lists only the
        archived sessions (the default lists only the others).
        ``subagents=False`` leaves out sub-subagent (child) conversations;
        the server includes them by default.
        """
        params: dict = {}
        if limit is not None:
            params["limit"] = limit
        if archived is not None:
            params["archived"] = "true" if archived else "false"
        if subagents is not None:
            params["subagents"] = "true" if subagents else "false"
        resp = self._request("GET", "/api/v2/sessions", params=params or None)
        return resp.json()["data"]

    def get_session(self, session_id: int | str) -> dict:
        """One session, with its ``messages`` and ``runs`` (a list of
        ``{"id", "status"}``). An archived session can still be read by id.
        404 (an ``httpx.HTTPStatusError``) if it is unknown or out of scope."""
        resp = self._request("GET", f"/api/v2/sessions/{_segment(session_id)}")
        return resp.json()["data"]

    def update_session(self, session_id: int | str, title: str | None) -> dict:
        """Rename a session and return it (without its messages).

        ``title`` is required and always sent, because the title is the only
        field. The server trims it and cuts it to 200 characters; an empty or
        blank title, or ``None`` (sent as null), clears it.
        """
        resp = self._request("PATCH", f"/api/v2/sessions/{_segment(session_id)}", json={"title": title})
        return resp.json()["data"]

    def delete_session(self, session_id: int | str, force: bool | None = None) -> None:
        """Archive a session; it is not deleted. Its messages, runs and events
        stay, it leaves the list and its live process stops.
        ``restore_session`` undoes it.

        The server refuses (409, an ``httpx.HTTPStatusError``) while the
        latest run is active (pending, running or waiting); ``force=True``
        archives it anyway. ``force`` is sent only when given.
        """
        params = {"force": "true" if force else "false"} if force is not None else None
        self._request("DELETE", f"/api/v2/sessions/{_segment(session_id)}", params=params)

    def restore_session(self, session_id: int | str) -> dict:
        """Bring an archived session back and return it (``archived_at`` is
        null again)."""
        resp = self._request("POST", f"/api/v2/sessions/{_segment(session_id)}/restore")
        return resp.json()["data"]

    # --- end Sessions ---

    # --- API keys ---
    # Account-wide admin: only a key over every agent (``"agents": "all"``)
    # may call these. Any other key gets a 403 (an ``httpx.HTTPStatusError``).
    # Keys are identified by name, not by id.

    def create_key(self, name: str, scope: dict) -> dict:
        """Create an API key and return it: ``{"name", "scope",
        "inserted_at", "token"}``.

        The ``token`` is returned only here, once. The server keeps just its
        hash and ``list_keys`` never shows it, so save it now.

        ``name`` is 1 to 100 characters and unique in the account (a 422
        raises on a duplicate or other validation error). ``scope`` is a dict:

        - ``{"kind": "api", "agents": "all"}``, or ``"agents": "created"`` for
          a creator key that makes Agents and sees only those, or
          ``"agents": [agent ids or slugs]``; ``"acts_for_people": True`` is
          optional.
        - ``{"kind": "worker", "gard_id": 3, "capabilities": ["llm", "tools"]}``
          for a worker key: ``gard_id`` is a gard of the account and
          ``capabilities`` a non-empty subset of ``llm`` and ``tools``.
        """
        resp = self._request("POST", "/api/v2/keys", json={"name": name, "scope": scope})
        return resp.json()["data"]

    def list_keys(self) -> list[dict]:
        """The account's keys: ``{"name", "scope", "inserted_at"}`` each.
        Tokens are never included."""
        resp = self._request("GET", "/api/v2/keys")
        return resp.json()["data"]

    def delete_key(self, name: str) -> None:
        """Revoke a key by name. Its next request is a 401, and a worker
        connected on a revoked worker key is disconnected. 404 if there is no
        such name."""
        self._request("DELETE", f"/api/v2/keys/{_segment(name)}")

    def rotate_key(self, name: str) -> dict:
        """Rotate an existing key by name and return it: ``{"name", "scope",
        "inserted_at", "token"}``.

        The new ``token`` is returned only here, once: save it now. Like the
        other key methods this is account-wide admin, so a creator key or a
        key over only some agents gets a 403 (an ``httpx.HTTPStatusError``).
        404 if there is no such name."""
        resp = self._request("POST", f"/api/v2/keys/{_segment(name)}/rotate")
        return resp.json()["data"]

    # --- end API keys ---

    # --- Workers ---

    def list_workers(self) -> list[dict]:
        """The workers currently connected to the account (not a registry of
        declared or sleeping serverless workers). Account-wide admin: only a
        key over every agent may call it, else 403.

        Each is ``{"worker_id", "capabilities", "tools" (names),
        "tool_count", "packs" ([{"pack", "tools"}]), "gard", "agents",
        "shared", "draining", "serverless", "connected_at"}``.
        """
        resp = self._request("GET", "/api/v2/workers")
        return resp.json()["data"]

    # --- end Workers ---

    # --- Serverless workers ---
    # A serverless worker is declared once (a ``wake_url`` and its tools) and
    # Norns wakes it with a signed request when work arrives. Account-wide
    # admin: only a key over every agent (all-agents key) may call these. Any
    # other key gets a 403 (an ``httpx.HTTPStatusError``). They are identified
    # by the numeric ``id``, not by ``worker_id``.

    def create_serverless_worker(
        self,
        worker_id: str,
        wake_url: str,
        *,
        tools: list[dict] | None = None,
        capabilities: list[str] | None = None,
        enabled: bool | None = None,
        agents: str | list[int | str] | None = None,
    ) -> dict:
        """Declare a serverless worker and return it. Only the fields given
        are sent. Needs an all-agents key, else 403.

        ``worker_id`` is unique in the account (a 422 raises when it is
        taken) and ``wake_url`` is the http(s) URL Norns calls to wake it.
        ``tools`` is a list of ``{"name", "description", "input_schema"}``
        dicts, each with an optional ``"pack"`` matching
        ``[a-z0-9][a-z0-9_.-]{0,62}``. ``capabilities`` is a non-empty subset
        of ``"llm"`` and ``"tools"`` (server default ``["tools"]``).
        ``enabled`` defaults to true on the server. ``agents`` is ``"all"``
        or a non-empty list of agent ids or slugs (server default: the
        account's default agent). Validation errors are a 422 and raise
        ``httpx.HTTPStatusError``.

        The returned dict has ``id``, ``worker_id``, ``wake_url``, ``tools``,
        ``capabilities``, ``enabled``, ``agents``, ``awake``,
        ``last_woken_at``, ``inserted_at``, ``updated_at`` and ``secret``.
        The ``secret`` is generated by the server, used to verify the HMAC
        signature on wake requests, and returned only here, once. Store it:
        it cannot be fetched again.
        """
        body: dict = {"worker_id": worker_id, "wake_url": wake_url}
        if tools is not None:
            body["tools"] = tools
        if capabilities is not None:
            body["capabilities"] = capabilities
        if enabled is not None:
            body["enabled"] = enabled
        if agents is not None:
            body["agents"] = agents
        resp = self._request("POST", "/api/v2/serverless_workers", json=body)
        return resp.json()["data"]

    def list_serverless_workers(self) -> list[dict]:
        """The account's serverless workers, each with its live ``awake`` and
        ``last_woken_at``. Never includes the ``secret``. ``list_workers``
        deliberately leaves serverless workers out, so they are listed only
        here. Needs an all-agents key, else 403."""
        resp = self._request("GET", "/api/v2/serverless_workers")
        return resp.json()["data"]

    def get_serverless_worker(self, id: int | str) -> dict:
        """One serverless worker, without its ``secret``. ``id`` is the
        numeric ``id`` field, not ``worker_id``; 404 if there is none. Needs
        an all-agents key, else 403."""
        resp = self._request("GET", f"/api/v2/serverless_workers/{_segment(id)}")
        return resp.json()["data"]

    def update_serverless_worker(
        self,
        id: int | str,
        *,
        worker_id: str | None = None,
        wake_url: str | None = None,
        tools: list[dict] | None = None,
        capabilities: list[str] | None = None,
        enabled: bool | None = None,
        agents: str | list[int | str] | None = None,
    ) -> dict:
        """Change a serverless worker and return it, without its ``secret``.
        Only the fields given are sent; they mean what they do in
        ``create_serverless_worker``. The secret cannot be changed or
        rotated. ``enabled=False`` withdraws the worker from the registry.
        404 if there is no such ``id``, 422 on a validation error (both raise
        ``httpx.HTTPStatusError``). Needs an all-agents key, else 403.
        """
        body: dict = {}
        if worker_id is not None:
            body["worker_id"] = worker_id
        if wake_url is not None:
            body["wake_url"] = wake_url
        if tools is not None:
            body["tools"] = tools
        if capabilities is not None:
            body["capabilities"] = capabilities
        if enabled is not None:
            body["enabled"] = enabled
        if agents is not None:
            body["agents"] = agents
        resp = self._request("PATCH", f"/api/v2/serverless_workers/{_segment(id)}", json=body)
        return resp.json()["data"]

    def delete_serverless_worker(self, id: int | str) -> None:
        """Delete a serverless worker. 404 if there is no such ``id``. Needs
        an all-agents key, else 403."""
        self._request("DELETE", f"/api/v2/serverless_workers/{_segment(id)}")

    def wake_serverless_worker(self, id: int | str) -> dict:
        """Ask Norns to wake a serverless worker now and return the server's
        answer: ``{"worker_id": "...", "status": "waking"}``. The server sends
        the signed wake asynchronously and answers 202, so this only means
        the wake was queued, not that the worker has connected; it should
        appear in ``list_workers`` shortly after. 404 if there is no such
        ``id``. Needs an all-agents key, else 403.
        """
        resp = self._request("POST", f"/api/v2/serverless_workers/{_segment(id)}/wake")
        return resp.json()["data"]

    # --- end Serverless workers ---

    # --- Run groups ---
    # A run group is a set of runs under one Agent that are listed, capped and
    # cancelled together. A run joins a group when the message that starts it
    # names the group; its child runs join too. ``agent`` is the Agent record
    # (id or name, as in the Agents API), not a subagent. An unknown group, or
    # one of another agent, is a 404 (an ``httpx.HTTPStatusError``).

    def list_run_groups(self, agent: int | str, status: str | None = None) -> list[dict]:
        """The Agent's run groups. ``status`` (``"open"``, ``"closed"``,
        ``"over_budget"`` or ``"cancelled"``) is sent only when given; the
        server ignores any other value and lists every group. Each group has
        ``id``, ``agent_id``, ``name``, ``status``, ``budget_usd`` (a decimal
        string or null), ``metadata``, ``created_by``, ``closed_at`` and
        ``inserted_at``. 404 if the agent is unknown or out of scope."""
        params = {"status": status} if status is not None else None
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/groups", params=params)
        return resp.json()["data"]

    def create_run_group(
        self,
        agent: int | str,
        name: str | None = None,
        budget_usd: float | str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """Create a run group and return it, with the detail fields of
        ``get_run_group``. Only the fields given are sent. ``name`` is at most
        200 characters; ``budget_usd`` must be greater than zero (the group
        stops taking runs once its spend passes it); ``metadata`` is a free
        form dict. A bad value is a 422 (an ``httpx.HTTPStatusError``); a
        404 if the agent is unknown or out of scope."""
        body: dict = {}
        if name is not None:
            body["name"] = name
        if budget_usd is not None:
            body["budget_usd"] = budget_usd
        if metadata is not None:
            body["metadata"] = metadata
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/groups", json=body)
        return resp.json()["data"]

    def get_run_group(self, agent: int | str, group_id: int | str) -> dict:
        """One run group, with its spend and runs by status: the fields of
        ``list_run_groups`` plus ``runs`` (a count per run status),
        ``spent_usd`` (a decimal string) and ``unpriced`` (runs with no known
        cost). 404 if the agent or group is unknown."""
        resp = self._request("GET", f"/api/v2/agents/{_segment(agent)}/groups/{_segment(group_id)}")
        return resp.json()["data"]

    def update_run_group(
        self,
        agent: int | str,
        group_id: int | str,
        *,
        name: str | None | object = _UNSET,
        budget_usd: float | str | None | object = _UNSET,
        metadata: dict | None | object = _UNSET,
    ) -> dict:
        """Change a run group and return it, with the detail fields of
        ``get_run_group``. Only the fields given are sent, so leaving one out
        (the default) keeps it, while passing ``None`` sends null: ``name=None``
        clears the name and ``budget_usd=None`` removes the cap. Raising the
        budget above the spend reopens a group that was ``over_budget``. A bad
        value (``budget_usd`` not above zero, a name over 200 characters) is a
        422 (an ``httpx.HTTPStatusError``); 404 if the agent or group is
        unknown."""
        body: dict = {}
        if name is not _UNSET:
            body["name"] = name
        if budget_usd is not _UNSET:
            body["budget_usd"] = budget_usd
        if metadata is not _UNSET:
            body["metadata"] = metadata
        resp = self._request("PATCH", f"/api/v2/agents/{_segment(agent)}/groups/{_segment(group_id)}", json=body)
        return resp.json()["data"]

    def list_run_group_runs(
        self,
        agent: int | str,
        group_id: int | str,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """The runs in a group, as run dicts. Each parameter is sent only when
        given. ``status`` filters by run status. ``limit`` defaults to 100 on
        the server and is capped at 500; a value that is not a positive
        integer falls back to the default. 404 if the agent or group is
        unknown."""
        params: dict = {}
        if status is not None:
            params["status"] = status
        if limit is not None:
            params["limit"] = limit
        resp = self._request(
            "GET", f"/api/v2/agents/{_segment(agent)}/groups/{_segment(group_id)}/runs", params=params or None)
        return resp.json()["data"]

    def close_run_group(self, agent: int | str, group_id: int | str) -> dict:
        """Close a group and return it, with the detail fields of
        ``get_run_group``: it takes no new runs, and runs under way finish.
        Only an open group changes; closing any other is not an error and
        returns it as it is. 404 if the agent or group is unknown."""
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/groups/{_segment(group_id)}/close")
        return resp.json()["data"]

    def cancel_run_group(self, agent: int | str, group_id: int | str) -> dict:
        """Cancel a group and return it, with the detail fields of
        ``get_run_group``: it takes no new runs, and the runs under way are
        cancelled. Cancelling a group already cancelled is not an error. 404
        if the agent or group is unknown."""
        resp = self._request("POST", f"/api/v2/agents/{_segment(agent)}/groups/{_segment(group_id)}/cancel")
        return resp.json()["data"]

    # --- end Run groups ---

    # --- Creator keys ---
    # Only an API key that may mint creator keys can call these; any other key
    # (a creator key itself included) gets a 403 (an ``httpx.HTTPStatusError``)
    # with a ``reason``. They see only the keys the calling key minted, and
    # address a key by name, not by id.

    def create_creator_key(self, name: str) -> dict:
        """Mint a creator key and return it: ``{"name", "scope",
        "inserted_at", "token"}``.

        The ``token`` is returned only here, once: save it now, since
        ``list_creator_keys`` never shows it. A missing or non-string
        ``name`` is a 422."""
        resp = self._request("POST", "/api/v2/creator_keys", json={"name": name})
        return resp.json()["data"]

    def list_creator_keys(self) -> list[dict]:
        """The creator keys the calling key minted: ``{"name", "scope",
        "inserted_at"}`` each. Tokens are never included."""
        resp = self._request("GET", "/api/v2/creator_keys")
        return resp.json()["data"]

    def delete_creator_key(self, name: str) -> None:
        """Revoke a creator key by name. 404 if the calling key did not mint
        it."""
        self._request("DELETE", f"/api/v2/creator_keys/{_segment(name)}")

    def rotate_creator_key(self, name: str) -> dict:
        """Rotate a creator key by name and return it: ``{"name", "scope",
        "inserted_at", "token"}``. The key's agents stay.

        The new ``token`` is returned only here, once: save it now. 404 if
        the calling key did not mint it."""
        resp = self._request("POST", f"/api/v2/creator_keys/{_segment(name)}/rotate")
        return resp.json()["data"]

    def get_creator_key(self, name: str) -> dict:
        """Show a creator key by name: ``{"name", "scope", "inserted_at",
        "spend"}``, where ``spend`` maps each window to ``{"spent_usd",
        "resets_at"}``. The token is never included. 404 if the calling key
        did not mint it."""
        resp = self._request("GET", f"/api/v2/creator_keys/{_segment(name)}")
        return resp.json()["data"]

    def set_creator_key_caps(
        self,
        name: str,
        *,
        hourly_usd: str | float | None | object = _UNSET,
        daily_usd: str | float | None | object = _UNSET,
    ) -> dict:
        """Cap a creator key's model spend in dollars per UTC hour and day,
        and return the key with its ``spend`` as ``get_creator_key`` does. A
        cap left out is unchanged; ``None`` removes it. A daily cap over the
        daily cap the calling key was minted with is a 422. 404 if the
        calling key did not mint it.

            client.set_creator_key_caps("ci", daily_usd="5")
        """
        caps: dict = {}
        if hourly_usd is not _UNSET:
            caps["hourly_usd"] = None if hourly_usd is None else str(hourly_usd)
        if daily_usd is not _UNSET:
            caps["daily_usd"] = None if daily_usd is None else str(daily_usd)
        resp = self._request("PATCH", f"/api/v2/creator_keys/{_segment(name)}", json={"spend_caps": caps})
        return resp.json()["data"]

    # --- end Creator keys ---


def _stream_events(
    ws_url: str,
    api_key: str,
    agent_id: int,
    run_id: int,
    timeout: float,
) -> Generator[StreamEvent, None, None]:
    """Connect to Phoenix WebSocket and yield events for a run."""
    url = f"{ws_url}/socket/websocket?token={api_key}&vsn=2.0.0"
    topic = f"agent:{agent_id}"
    ref_counter = 0

    def next_ref() -> str:
        nonlocal ref_counter
        ref_counter += 1
        return str(ref_counter)

    with websockets.sync.client.connect(url) as ws:
        # Join the agent channel
        join_ref = next_ref()
        join_msg = json.dumps([join_ref, next_ref(), topic, "phx_join", {"run_id": run_id}])
        ws.send(join_msg)

        # Wait for join reply
        reply = json.loads(ws.recv(timeout))
        if isinstance(reply, list) and len(reply) >= 5 and reply[3] == "phx_reply":
            status = reply[4].get("status")
            if status != "ok":
                raise ConnectionError(f"Failed to join channel {topic}: {reply[4]}")

        # Read events
        while True:
            try:
                raw = ws.recv(timeout)
            except TimeoutError:
                raise TimeoutError(f"Stream timed out after {timeout}s")

            msg = json.loads(raw)
            if not isinstance(msg, list) or len(msg) < 5:
                continue

            _join_ref, _ref, _topic, event, payload = msg

            if event in ("phx_reply", "phx_close", "phx_error", "heartbeat"):
                if event == "phx_error":
                    yield StreamEvent(type="error", data=payload)
                    return
                if event == "phx_close":
                    return
                continue

            stream_event = StreamEvent(type=event, data=payload)
            yield stream_event

            if event in ("completed", "error"):
                return


def _parse_agent(data: dict) -> AgentResponse:
    """Parse an agent dict from the API into an AgentResponse."""
    return AgentResponse(
        id=data["id"],
        name=data["name"],
        status=data.get("status", "active"),
        model=data.get("model", ""),
        mode=data.get("mode", "task"),
        system_prompt=data.get("system_prompt", ""),
        max_steps=data.get("max_steps", 50),
    )


# Chars kept of a tool result from a turn that has been answered. A
# context-cost policy, applied here because the worker is what holds the
# plaintext; core forwards results untouched. It was 200, which cut most
# results (a catalog, a fetched JSON document) to a stub that agents then
# misread as the whole answer; earlier turns read back from the prompt
# cache, so keeping more costs little. The marker says how to get the rest.
TOOL_RESULT_CAP = 4000
TRUNCATED = "\n...(cut here to save space: {dropped} more characters; call the tool again for the full result)"


def _compose_system_prompt(task: dict) -> str:
    """The prompt the model sees: the def's prompt verbatim, then the
    subagent's goal, the conversation summary and the date the orchestrator
    put in the envelope."""
    prompt = task.get("system_prompt") or ""
    summary = task.get("summary")
    date = task.get("date")
    goal = task.get("goal")
    if isinstance(goal, dict) and goal:
        prompt += "\n\n" + _render_goal(goal)
    if isinstance(summary, str) and summary:
        prompt += "\n\nSummary of earlier conversation: " + summary
    if date:
        prompt += f"\n\nCurrent date: {date}."
    return prompt


def _render_goal(goal: dict) -> str:
    """The subagent's active goal (core's `goal` envelope field) as prompt
    text. Core sends data only; the wording lives here."""
    lines = [f"## Your goal: {goal.get('title', '')}"]
    if goal.get("target"):
        lines.append(f"Target: {goal['target']}")
    done_when = goal.get("done_when") or []
    if done_when:
        lines.append("Done when:")
        lines.extend(f"- {check}" for check in done_when)
    metric = goal.get("metric")
    if isinstance(metric, dict) and metric.get("name"):
        better = "lower" if metric.get("direction") == "down" else "higher"
        unit = f" {metric['unit']}" if metric.get("unit") else ""
        text = f"Metric: {metric['name']}{unit}, {better} is better"
        if metric.get("target") is not None:
            text += f", target {_num(metric['target'])}"
        value = metric.get("value")
        text += f", latest reading {_num(value)}" if value is not None else ", no reading yet"
        lines.append(text + ".")
    if goal.get("deadline"):
        lines.append(f"Deadline: {goal['deadline']}.")
    budget = goal.get("budget")
    if isinstance(budget, dict) and budget.get("usd") is not None:
        lines.append(f"Budget: ${_num(budget['usd'])} for the whole goal (goal_read shows spend so far).")
    milestones = goal.get("milestones") or []
    if milestones:
        lines.append("Milestones:")
        for m in milestones:
            mark = "x" if m.get("status") == "done" else " "
            text = f"- [{mark}] #{m.get('id')} {m.get('title', '')}"
            if m.get("check") and m.get("status") != "done":
                text += f" (check: {m['check']})"
            if m.get("due_at") and m.get("status") != "done":
                text += f" (due {m['due_at'][:10]})"
            lines.append(text)
    note = goal.get("status_note")
    lines.append(f"Status note (v{goal.get('note_version', 0)}): {note}" if note else "Status note: none yet.")
    lines.append(
        "Work toward this goal across runs. Keep the status note current with goal_update "
        "(where things stand, what you learned, what is next) so the next run can pick up from it, "
        "record the metric when you measure it, and complete a milestone with milestone_complete "
        "only once its check passes, with the evidence."
    )
    return "\n".join(lines)


def _num(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _render_message(msg: dict) -> dict:
    """Render a kinded message — one the orchestrator resolved itself — to
    plain content. Messages without a kind pass through untouched."""
    kind = msg.get("kind")
    if not kind:
        return msg
    out = {k: v for k, v in msg.items() if k not in ("kind", "data")}
    out["content"] = _render_kind(kind, msg.get("data") or {}, msg.get("content"))
    return out


def _encode(value) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _render_kind(kind: str, data: dict, content) -> str:
    if kind == "inherited_context":
        return "[Inherited context from parent agent]\n" + _encode(content)
    if kind == "timer_completed":
        return "Timer completed."
    if kind == "tool_denied":
        return f"Tool '{data.get('tool_name')}' is not in this agent's allowed tools."
    if kind == "subagent_denied":
        reason = data.get("reason")
        if reason == "disabled":
            return "This agent is not permitted to launch sub-agents."
        if reason == "max_depth":
            return (
                f"Sub-agent nesting limit reached (max depth {data.get('max_depth')}). "
                "Do the work in this agent instead of delegating further."
            )
        return f"Agent '{data.get('agent_name')}' is not in this agent's allowed sub-agents."
    if kind == "subagent_list_denied":
        return "Listing agents is not permitted for this agent."
    if kind == "subagent_not_found":
        return f"Agent '{data.get('agent_name')}' not found"
    if kind == "subagent_self":
        return "Cannot launch self as a sub-agent"
    if kind == "subagent_missing":
        return f"Sub-agent run {data.get('run_id')} no longer exists, so its result cannot be recovered."
    if kind == "subagent_busy":
        return (
            f"Agent '{data.get('agent_name')}' is still working on an earlier task for this "
            "conversation. Wait for its result before giving it another."
        )
    if kind == "subagent_launch_failed":
        return f"Failed to launch agent '{data.get('agent_name')}': {data.get('reason')}"
    if kind == "subagent_completed":
        return json.dumps({"run_id": data.get("run_id"), "status": "completed", "output": content or ""})
    if kind == "subagent_failed":
        return json.dumps({"run_id": data.get("run_id"), "status": "failed", "error": content or ""})
    if kind == "list_agents":
        return json.dumps(data.get("agents") or [])
    if kind.startswith("ask_"):
        return _render_ask(kind[4:], data, content)
    if content in (None, ""):
        return _encode(data)
    return _encode(content)


def _render_ask(status: str, data: dict, content) -> str:
    """An ask_agent result: how the ask ended, and the answer when there is one."""
    agent = data.get("agent")
    if status == "no_grant":
        return f"Agent '{agent}' has not granted this agent access, so the question was not asked."
    if status == "door_required":
        return f"Agent '{agent}' can be asked at several doors; name one: {', '.join(data.get('doors') or [])}."
    out: dict[str, Any] = {"status": status, "agent": agent, "door": data.get("door")}
    if data.get("run_id") is not None:
        out["run_id"] = data.get("run_id")
    if status == "answered":
        out["answer"] = content or ""
    elif status == "declined":
        out["note"] = "The agent's owner declined to answer."
    elif status == "timed_out":
        out["note"] = "No answer before the deadline."
    elif status == "failed":
        out["error"] = content or data.get("reason") or "failed"
    return json.dumps(out)


COMPACTION_INSTRUCTION = (
    "Write a summary of the conversation so far for your own future reference. "
    "You will continue the same task with only this summary and the most recent "
    "messages, so keep every fact you would need: the task and its constraints, "
    "decisions made and why, files and identifiers touched, what was tried and "
    "failed, what remains to be done, and anything the user asked for that is not "
    "finished. Fold in the earlier summary if there is one. Write prose or terse "
    "notes, no preamble, no commentary about summarising."
)


def _compose_compaction_prompt(task: dict) -> str:
    """The def's prompt (so the summary is written from the agent's point of
    view) plus the earlier summary, for a purpose="compact" task."""
    prompt = task.get("system_prompt") or ""
    summary = task.get("summary")
    if isinstance(summary, str) and summary:
        prompt += "\n\nSummary of earlier conversation: " + summary
    return prompt


def _compaction_messages(task: dict) -> list[dict]:
    """The folded history, rendered, then the instruction."""
    rendered = [_render_message(m) for m in task.get("messages", [])]
    return rendered + [{"role": "user", "content": COMPACTION_INSTRUCTION}]


# One response's ceiling when the agent does not set one. Higher than a
# provider's own floor because a coding agent writes files in a single
# turn, and a turn that reaches the ceiling comes back cut off.
DEFAULT_MAX_TOKENS = 8192


def _max_tokens(task: dict) -> int:
    """The agent's cap, from the task envelope, or ours."""
    value = task.get("max_tokens")
    return value if isinstance(value, int) and value > 0 else DEFAULT_MAX_TOKENS


class _HistoryCache:
    """The message list core last sent this worker, per run.

    Once a worker joins with ``features: ["message_cache"]``, core sends a
    run's later steps as the change since the last task on this connection:
    ``messages_delta: {base_count, drop, append}`` — of the ``base_count``
    messages held, drop the first ``drop``, append the rest. A delta against
    a base this worker does not hold is a miss: the worker answers
    ``message_cache_miss`` and core resends the whole list. Bounded by run
    count; the run used longest ago goes first.
    """

    def __init__(self, max_runs: int = 256):
        self._runs: dict[Any, list] = {}
        self._max_runs = max_runs

    def resolve(self, task: dict) -> dict | None:
        """The task with ``messages`` filled in, or None on a miss."""
        if task.get("purpose") == "compact":
            # A prefix to summarise, not the history; leaves the cache alone.
            return task

        run_id = task.get("run_id")
        delta = task.get("messages_delta")

        if delta is None:
            messages = task.get("messages")
            if run_id is not None and isinstance(messages, list):
                self._remember(run_id, messages)
            return task

        previous = self._runs.get(run_id)
        if previous is None or len(previous) != delta.get("base_count"):
            return None

        messages = previous[delta.get("drop", 0):] + list(delta.get("append", []))
        self._remember(run_id, messages)
        resolved = {k: v for k, v in task.items() if k != "messages_delta"}
        resolved["messages"] = messages
        return resolved

    def _remember(self, run_id, messages: list):
        self._runs.pop(run_id, None)
        self._runs[run_id] = messages
        while len(self._runs) > self._max_runs:
            del self._runs[next(iter(self._runs))]


def _messages_for_task(task: dict) -> list[dict]:
    """Rendered messages, elided unless core manages the context itself."""
    rendered = [_render_message(m) for m in task.get("messages", [])]
    if task.get("context_policy"):
        return rendered
    return _elide_old_tool_results(rendered)


def _elide_old_tool_results(messages: list[dict]) -> list[dict]:
    """Cap tool results from before the turn in progress.

    The turn is everything after the newest user message, and its results
    stay whole however many there are. The model asked for them and has only
    this list to answer from: a result capped before the turn ends is one it
    answers without, and several calls in one step put all but the last few
    out of reach before it has read any. Earlier turns have been answered,
    so theirs are capped. A list with no user message is all one turn.

    The cut also only moves when a turn starts, so within a run the history
    sent is a prefix of the next step's and reads back from the cache.
    """
    turn = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    out = []
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if (i < turn and msg.get("role") == "tool"
                and isinstance(content, str) and len(content) > TOOL_RESULT_CAP):
            dropped = len(content) - TOOL_RESULT_CAP
            msg = {**msg, "content": content[:TOOL_RESULT_CAP] + TRUNCATED.format(dropped=dropped)}
        out.append(msg)
    return out


def _cache_breakpoints(llm_messages: list[dict]) -> list[dict]:
    """Cache the system prompt and everything up to the newest message.

    A run's history only grows between steps, so this call's tail is the
    next call's prefix and gets read back at the cached rate. The points are
    relative, so they follow compaction when it rewrites the history.
    LiteLLM drops them for providers that cache on their own.
    """
    points = [{"location": "message", "role": "system"}]
    if llm_messages:
        points.append({"location": "message", "index": len(llm_messages) - 1})
    return points


def _final_output(messages: list[dict], content) -> str:
    """The run's output when the model stops. A turn can say something
    substantive alongside a tool call and then end with an empty "stop" turn;
    fall back to the last non-empty assistant text rather than losing it."""
    text = content if isinstance(content, str) else ""
    if text.strip():
        return text
    for msg in reversed(messages):
        c = msg.get("content")
        if msg.get("role") == "assistant" and isinstance(c, str) and c.strip():
            return c
    return text


def _to_litellm_messages(messages: list[dict]) -> list[dict]:
    """Translate neutral-format messages to LiteLLM/OpenAI format.

    Neutral format tool_calls use {id, name, arguments (object)}.
    OpenAI format expects {id, type: "function", function: {name, arguments (JSON string)}}.
    """
    result = []
    for msg in messages:
        role = msg.get("role", "")

        if role == "assistant" and msg.get("tool_calls"):
            converted_calls = []
            for tc in msg["tool_calls"]:
                args = tc.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args)
                converted_calls.append({
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": args,
                    },
                })
            result.append({
                "role": "assistant",
                "content": msg.get("content", "") or None,
                "tool_calls": converted_calls,
            })
        elif role == "tool":
            # Ensure tool results have the right field name for LiteLLM
            result.append({
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id", msg.get("id", "")),
                "content": msg.get("content", ""),
            })
        else:
            content = msg.get("content")
            if isinstance(content, dict):
                # An opaque block this worker holds no key for, or structured
                # content: send it encoded rather than crash the call.
                msg = {**msg, "content": json.dumps(content)}
            result.append(msg)

    return result


def _to_litellm_tools(tools: list[dict]) -> list[dict]:
    """Translate neutral tool definitions to LiteLLM/OpenAI format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {}),
            },
        }
        for t in tools
    ]


def _from_litellm_response(response) -> dict:
    """Translate a LiteLLM response to Norns neutral wire format."""
    choice = response.choices[0]
    message = choice.message

    content = message.content or ""

    tool_calls: list[dict] = []
    if message.tool_calls:
        for tc in message.tool_calls:
            arguments = tc.function.arguments
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            tool_calls.append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": arguments,
            })

    # LiteLLM normalizes finish_reason to OpenAI values
    finish_reason_map = {
        "stop": "stop",
        "tool_calls": "tool_call",
        "length": "length",
        "content_filter": "stop",
    }
    finish_reason = finish_reason_map.get(choice.finish_reason, choice.finish_reason)

    usage = {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }
    # input_tokens counts cache reads and writes too; these say how many of
    # each, since providers price them differently from plain input.
    details = getattr(response.usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None)
    if isinstance(cached, int):
        usage["cache_read_tokens"] = cached
    written = getattr(details, "cache_creation_tokens", None)
    if isinstance(written, int):
        usage["cache_write_tokens"] = written

    result: dict[str, Any] = {
        "status": "ok",
        "content": content,
        "finish_reason": finish_reason,
        "usage": usage,
    }
    # The model that served the call, so core can price it from the event.
    model = getattr(response, "model", None)
    if isinstance(model, str) and model:
        result["model"] = model
    if tool_calls:
        result["tool_calls"] = tool_calls

    return result
