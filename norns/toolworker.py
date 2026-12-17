"""A worker that serves tools and nothing else.

    from norns import ToolWorker, tool, in_pack

    @tool
    def github_prs(repo: str) -> str:
        repos = tool_settings().get("repos", [])
        ...

    ToolWorker("https://norns.example", api_key=key).run(
        in_pack("github", [github_prs]), worker_id="norns-tools", serve_agents="all"
    )

It joins with capability "tools" only, defines no Agent and pushes no
definition, so it can serve packs to any Agent its key and `serve_agents`
cover without touching their definitions. An Agent uses its tools by
naming them or their pack. Each call gets the serving run's context:
`current_run_id()`, `current_caller()`, `current_agent_id()`,
`tool_settings()`, `credential()` and `gateway_url()`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable

from norns.agent import Agent, ToolDef
from norns.client import Norns

# The tools ride on an Agent that exists only in this process: the worker
# loop groups tools by Agent. It is never created on the server.
_CARRIER = "tools"


class ToolWorker(Norns):
    """Serves tools only: no model calls, no Agent definitions.

    `on_join`, if given, runs in a thread after every successful join (to
    nudge work that queued while the worker was away), so the worker's own
    loop is not held up.
    """

    def __init__(self, url: str, *, api_key: str | None = None, on_join: Callable[[], None] | None = None):
        super().__init__(url, api_key=api_key)
        self._capabilities = ["tools"]
        self._on_join = on_join

    def run(
        self,
        tools: Iterable[ToolDef] | Agent | list[Agent],
        *,
        worker_id: str | None = None,
        serve_agents: str | list | None = None,
        capabilities: list[str] | None = None,
        gard: str | int | None = None,
        claim_token: str | None = None,
        shutdown_timeout: float | None = None,
        connectors: list | None = None,
    ):
        """Connect and serve `tools` until told to stop. Blocks.

        `tools` is a list of tools (`@tool` functions, `in_pack(...)`), or
        Agents whose tools to serve (their definitions are not pushed).
        `serve_agents` is the agent scope to join with: "all", "shared"
        (the Agents set to shared workers), or Agent ids/slugs; None leaves
        it to the key's scope. `capabilities` defaults to ["tools"]; a
        shared worker that also serves its Agents' model calls passes
        ["llm", "tools"]. Everything else is as in `Norns.run`.
        """
        super().run(
            _carrier(tools),
            worker_id=worker_id,
            gard=gard,
            claim_token=claim_token,
            capabilities=capabilities or ["tools"],
            shutdown_timeout=shutdown_timeout,
            connectors=connectors,
            serve_agents=serve_agents,
        )

    def _ensure_agent(self, agent: Agent):
        # The carrier groups tools in this process; it is no Agent anyone can message.
        return

    def _push_definition(self, *args, **kwargs):
        return

    def _check_join_reply(self, msg):
        super()._check_join_reply(msg)
        if self._on_join is not None:
            threading.Thread(target=self._on_join, daemon=True).start()


def _carrier(tools) -> list[Agent]:
    if isinstance(tools, Agent):
        return [tools]
    tools = list(tools)
    if tools and all(isinstance(t, Agent) for t in tools):
        return tools
    if not all(isinstance(t, ToolDef) for t in tools):
        raise TypeError("ToolWorker.run takes tools (@tool functions) or Agents")
    return [Agent(name=_CARRIER, tools=tools)]
