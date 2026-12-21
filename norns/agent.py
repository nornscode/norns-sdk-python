"""Agent definition and tool decorator."""

from __future__ import annotations

import inspect
import re
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Callable, get_type_hints


@dataclass
class ToolDef:
    """A tool that an agent can call."""

    name: str
    description: str
    input_schema: dict
    handler: Callable
    side_effect: bool = False
    # The pack this tool belongs to: a short lowercase name grouping it with
    # related tools ("coding"). An Agent can allow a whole pack with
    # `packs=[...]`. A label only; calls still go by tool name.
    pack: str | None = None
    # The credentials this tool uses (Norns.Credentials names, the same ones
    # the agent lists in `Agent(credentials=[...])`). Optional: for an OAuth
    # credential, it lets Norns check the person the run acts for has signed
    # in before calling the tool, and ask them to if not.
    credentials: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.pack is not None and not _PACK_NAME.match(self.pack):
            raise ValueError(
                f"Tool '{self.name}': pack must be lowercase letters, digits, '_', '.' or '-' "
                f"(up to 63, starting with a letter or digit), got {self.pack!r}"
            )

    def to_registration(self) -> dict:
        """Convert to the wire format for worker registration."""
        registration = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "side_effect": self.side_effect,
        }
        if self.pack is not None:
            registration["pack"] = self.pack
        if self.credentials:
            registration["credentials"] = list(self.credentials)
        return registration


_PACK_NAME = re.compile(r"\A[a-z0-9][a-z0-9_.-]{0,62}\Z")


def in_pack(pack: str, tools: list[ToolDef]) -> list[ToolDef]:
    """The same tools, each put in `pack`.

        coding = in_pack("coding", [provision_environment, start_coding_agent])
    """
    return [replace(t, pack=pack) for t in tools]


def tool(
    fn: Callable | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    side_effect: bool = False,
    pack: str | None = None,
    credentials: list[str] | None = None,
) -> ToolDef | Callable:
    """Decorator to define a tool from a function.

    Usage:
        @tool
        def search(query: str) -> str:
            '''Search the web.'''
            return results

        @tool(side_effect=True)
        def send_email(to: str, subject: str, body: str) -> str:
            '''Send an email.'''
            ...

        @tool(pack="coding")
        def open_pull_request(repo: str, branch: str) -> str:
            '''Open a pull request.'''
            ...

        @tool(credentials=["gmail"])
        def search_my_mail(query: str) -> str:
            '''Search the caller's Gmail.'''
            # A stand-in the gateway swaps for that person's token.
            headers = {"Authorization": f"Bearer {credential('gmail')}"}
            ...
    """

    def wrap(f: Callable) -> ToolDef:
        tool_name = name or f.__name__
        tool_desc = description or (f.__doc__ or "").strip() or tool_name
        schema = _infer_schema(f)

        return ToolDef(
            name=tool_name,
            description=tool_desc,
            input_schema=schema,
            handler=f,
            side_effect=side_effect,
            pack=pack,
            credentials=list(credentials or []),
        )

    if fn is not None:
        return wrap(fn)
    return wrap


def _infer_schema(fn: Callable) -> dict:
    """Infer JSON Schema from function type hints."""
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    sig = inspect.signature(fn)
    properties = {}
    required = []

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue

        type_hint = hints.get(param_name)
        json_type = _python_type_to_json(type_hint)
        properties[param_name] = {"type": json_type}

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def _python_type_to_json(type_hint: Any) -> str:
    """Map Python types to JSON Schema types."""
    if type_hint is None:
        return "string"

    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }

    # Handle Optional, Union, etc. by checking origin
    origin = getattr(type_hint, "__origin__", None)
    if origin is not None:
        # For List[X], Dict[X, Y], etc.
        return type_map.get(origin, "string")

    return type_map.get(type_hint, "string")


@dataclass
class Agent:
    """Declarative agent definition.

    Usage:
        agent = Agent(
            name="support-bot",
            model="anthropic/claude-sonnet-5",
            system_prompt="You are a support agent.",
            tools=[my_tool],
        )

    The model field is the model name as known to the LLM provider (e.g.
    "claude-sonnet-5", "gpt-4o"). Set the llm_provider on the
    Agent to tell the SDK which provider to use (defaults to "anthropic").
    """

    name: str
    model: str = "claude-sonnet-5"
    llm_provider: str = "anthropic"
    system_prompt: str = ""
    tools: list[ToolDef] = field(default_factory=list)
    # Deprecated and ignored. Norns never read it: a conversation is started
    # by sending a message with a conversation_key, not by the definition.
    mode: str | None = None
    checkpoint_policy: str = "on_tool_call"
    context_strategy: str = "sliding_window"
    context_window: int = 20
    max_steps: int = 50
    on_failure: str = "retry_last_step"
    # {"compact_at": input_tokens, "keep": messages}: fold older history into
    # a summary once a response reports compact_at tokens. Pair it with
    # context_strategy="none"; the summarisation is served by this worker.
    context_policy: dict | None = None
    # The cap on one response. None leaves it to the worker's default;
    # raise it for agents whose turns are long, such as a coding harness
    # writing a whole file in one go.
    max_tokens: int | None = None
    # Names from `tools` this agent is offered. None offers every tool
    # registered in the tenant — including other agents' tools when one
    # worker serves several. Built-ins don't belong here: `builtins` picks
    # those.
    allowed_tools: list[str] | None = None
    # The Norns built-ins this agent is offered, by name: ask_human, wait,
    # launch_agent, list_agents, inspect_run, history_describe,
    # history_search, history_query, schedule, list_schedules,
    # cancel_schedule, ask_agent (ask another Agent through a grant) and
    # publish (announce an event other Agents can subscribe to). None
    # offers every one except ask_agent and publish, which an agent gets
    # only by naming them; [] offers none. The server also refuses a call to one left
    # out, so a model can't name its way in.
    builtins: list[str] | None = None
    # Packs whose tools this agent is offered, alongside allowed_tools. Any
    # worker's packs, not only this one's: a pack is resolved on the server
    # each time tools are offered, so a tool added to it later is included.
    # Setting it limits the agent to these packs plus allowed_tools.
    packs: list[str] | None = None
    # Who counts as this agent's owner for caller_rules: callers written as
    # "<kind>:<id>", e.g. "person:slack-acme:U123" (connection name and the
    # sender's id) or "api:pls-web" (an API key's name).
    owners: list[str] | None = None
    # Rules on who may use which tools, by who the run acts for and where
    # the request came from. Each rule: {"tools": [names or "prefix_*"],
    # "callers": ["owner" | "person" | "agent" | "trigger" | "api" |
    # "<kind>:<id>"], "shared": False}. "shared": False turns the tools off
    # for requests from shared channels. Personal tools, owner only and
    # never in a shared channel:
    #   caller_rules=[{"tools": ["gmail_*"], "callers": ["owner", "trigger"], "shared": False}]
    caller_rules: list[dict] | None = None
    # Credentials (secrets kept by Norns) this agent's tool calls get
    # stand-ins for, by name. A tool reads one with norns.credential(name)
    # and sends its request through norns.gateway_url(host); the secret
    # itself never reaches this worker.
    credentials: list[str] | None = None
    # "on_demand" sends the model only the names of its tools, inside a
    # find_tools built-in that loads the definitions it needs; built-ins and
    # always_loaded are sent in full. Cuts the prompt for agents with many
    # tools. "code" sends a run_code tool in their place: the model writes a
    # short Python program that calls its tools as functions (norns.code;
    # a worker must serve code_tool()). None (the default) sends every
    # definition on every step.
    load_tools: str | None = None
    # True adds run_code beside the tools, for programs when a task chains
    # several calls. Same worker requirement as load_tools="code".
    code: bool = False
    # With load_tools="on_demand": tools or packs, by name, sent in full on
    # every step anyway, for what nearly every turn uses.
    always_loaded: list[str] | None = None
    # Per-pack settings, by pack name: {"github": {"repos": ["acme/*"]}}.
    # Each call to a tool in that pack carries its pack's settings, and the
    # tool reads them with norns.tool_settings(). Set by the definition,
    # never by the model, so a shared tool worker can scope itself per
    # agent (which repos, which teams). They allow no tools by themselves.
    settings: dict[str, dict] | None = None
    # Sub-agent policy, sent as-is: {"mode": "open" | "allowlist" |
    # "disabled", "allowed_agents": [names], "allow_list_agents": bool,
    # "max_depth": int}. None leaves the server's default (open, depth 3).
    subagents: dict | None = None
    # When this agent is launched as a sub-agent: "per_launch" gives every
    # launch a fresh conversation, "per_parent" reuses one per parent
    # conversation. None leaves it to the server.
    subagent_conversation: str | None = None
    # Agents built from one pattern (one per chat group, say) share a
    # family, and the dashboard folds them under it. Sent with realm
    # definitions (Norns.run(realm=...), NornsClient.define).
    family: str | None = None
    # Its place in the Agent's graph, pinned: "entry_point" (a front door
    # people or channels talk to) or "subagent" (a helper something else
    # starts). None leaves it to the server, which works it out from
    # launches and channels, and keeps any role pinned on the dashboard.
    role: str | None = None
    # One line on what it is for, shown on the dashboard. None keeps what
    # the server has.
    purpose: str | None = None
    # What a person's message does when this agent's conversation is already
    # working: "queue" (the server's default: wait its turn), "steer"
    # (supersede the run under way and restart with every unanswered
    # message) or "interrupt" (supersede it, start nothing). None leaves it
    # to the server.
    input_policy: str | None = None
    # Under steer or interrupt, how long a new run waits for more messages
    # before its first model call, so a burst becomes one run. None leaves
    # the server's default (1500 ms under steer/interrupt, 0 under queue).
    debounce_ms: int | None = None

    def __post_init__(self):
        if self.mode is not None:
            warnings.warn(
                f"Agent '{self.name}': mode is deprecated and ignored; Norns never read it. "
                "Start a conversation by sending a message with a conversation_key.",
                DeprecationWarning,
                stacklevel=3,
            )
        if self.role not in (None, *ROLES):
            raise ValueError(
                f"Agent '{self.name}': role must be one of {', '.join(ROLES)}, got {self.role!r}"
            )
        if self.input_policy not in (None, *INPUT_POLICIES):
            raise ValueError(
                f"Agent '{self.name}': input_policy must be one of "
                f"{', '.join(INPUT_POLICIES)}, got {self.input_policy!r}"
            )
        if self.subagent_conversation not in (None, *SUBAGENT_CONVERSATIONS):
            raise ValueError(
                f"Agent '{self.name}': subagent_conversation must be one of "
                f"{', '.join(SUBAGENT_CONVERSATIONS)}, got {self.subagent_conversation!r}"
            )
        if self.settings is not None and not (
            isinstance(self.settings, dict)
            and all(isinstance(k, str) and isinstance(v, dict) for k, v in self.settings.items())
        ):
            raise ValueError(
                f"Agent '{self.name}': settings must map pack names to dicts, "
                f'e.g. {{"github": {{"repos": ["acme/*"]}}}}'
            )
        if self.allowed_tools is not None:
            # A name the worker doesn't provide is always a mistake: the
            # server would offer nothing for it.
            known = {t.name for t in self.tools}
            unknown = [n for n in self.allowed_tools if n not in known]
            if unknown:
                raise ValueError(
                    f"Agent '{self.name}': allowed_tools names {unknown} not in its tools "
                    f"({sorted(known)}); built-ins are chosen with builtins="
                )

    def to_registration(self) -> dict:
        """Convert to the wire format for worker registration."""
        return {
            "name": self.name,
            "model": self.model,
            "system_prompt": self.system_prompt,
            "checkpoint_policy": self.checkpoint_policy,
            "context_strategy": self.context_strategy,
            "context_window": self.context_window,
            "max_steps": self.max_steps,
            "on_failure": self.on_failure,
            "context_policy": self.context_policy,
            "allowed_tools": self.allowed_tools,
            "subagents": self.subagents,
            "subagent_conversation": self.subagent_conversation,
            "tools": [t.name for t in self.tools],
        }


SUBAGENT_CONVERSATIONS = ("per_launch", "per_parent")
INPUT_POLICIES = ("queue", "steer", "interrupt")
ROLES = ("entry_point", "subagent")
