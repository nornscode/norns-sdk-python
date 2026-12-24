# norns-sdk

[![CI](https://github.com/nornscode/norns-sdk-python/actions/workflows/ci.yml/badge.svg)](https://github.com/nornscode/norns-sdk-python/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/norns-sdk)](https://pypi.org/project/norns-sdk/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Python SDK for [Norns](https://github.com/nornscode/norns).

```bash
pip install norns-sdk
```

The SDK has two parts. `Norns` is the worker — it connects to the server, registers your agent, and sits in a loop handling tasks. `NornsClient` is for sending messages and reading results from application code (your Slack bot, web backend, CLI, etc).

## Worker

```python
import os
from norns import Norns, Agent, tool

@tool
def search_docs(query: str) -> str:
    """Search product documentation."""
    return db.vector_search(query)

@tool(side_effect=True)
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a customer."""
    smtp.send(to=to, subject=subject, body=body)
    return f"Email sent to {to}"

agent = Agent(
    name="support-bot",
    model="claude-sonnet-5",
    system_prompt="You are a customer support agent. Look up docs and help customers.",
    tools=[search_docs, send_email],
    on_failure="retry_last_step",
)

norns = Norns("http://localhost:4000", api_key=os.environ["NORNS_API_KEY"])
norns.run(agent)  # LLM API keys read from env (ANTHROPIC_API_KEY, OPENAI_API_KEY, etc.)
```

`norns.run()` connects via WebSocket, registers the agent (or a list of agents — see [Several agents, one worker](#several-agents-one-worker)) and tools, then blocks forever handling `llm_task` and `tool_task` dispatches. LLM calls go through [LiteLLM](https://github.com/BerriAI/litellm), so any supported provider works. Norns never sees your API keys — your worker makes all external calls.

### Gards

A [gard](https://github.com/nornscode/norns/blob/main/docs/gards.md) pins all of a run's tool dispatch to one worker — worker affinity for coding agents and other filesystem-bound work. Create one (`nornsctl gards create` prints the claim token once), then claim it:

```python
norns.run(agent, gard=3, claim_token="tok_...")
```

A worker in a gard serves only runs bound to that gard, and vice versa. Tool handlers can expose service ports for the dashboard — the gard is inferred from the connection:

```python
norns.register_port(3000, name="react", url="http://localhost:3000")
```

A fatally rejected claim (bad token, destroyed gard) raises `JoinError` instead of reconnect-looping; `GardDestroyed` is raised if the gard is destroyed while the worker is connected.

A worker inside a gard should hold a [scoped key](https://github.com/nornscode/norns/blob/main/docs/gards.md#scoped-worker-keys) (`nrnw_...`) rather than the tenant key: it can join the worker socket, claim its gard and serve tasks, and nothing else. With one, `run()` skips the agent registration, since the key cannot reach the REST API; register the definitions with a tenant key instead. Pass `capabilities=["tools"]` for a worker with no LLM access, matching what the key allows. `KeyRevoked` is raised if the key is revoked while the worker is connected.

```python
norns = Norns(url, api_key=os.environ["NORNS_API_KEY"])  # nrnw_...
norns.run(agent, gard=3, claim_token="tok_...", capabilities=["tools"])
```

### Shutdown

On SIGTERM or SIGINT the worker drains instead of dying mid-task: it tells Norns to stop sending it work, finishes the tasks it already holds, reports their results, leaves the channel, and `run()` returns. Tasks still running after `shutdown_timeout` seconds (default 30, or `NORNS_SHUTDOWN_TIMEOUT`) are dropped and Norns re-dispatches them. A second signal exits immediately.

```python
norns.run(agent, shutdown_timeout=60)
```

`norns.shutdown()` requests the same drain from code — a tool handler or another thread can call it. New work that arrives while a worker drains queues until its replacement connects, so a connector restarted by a supervisor loses nothing.

## Client

```python
import os
from norns import NornsClient

client = NornsClient("http://localhost:4000", api_key=os.environ["NORNS_API_KEY"])

# Fire-and-forget
run = client.send_message("support-bot", "Where's my order?")
# run.run_id, run.status == "accepted"

# Wait for completion
result = client.send_message("support-bot", "Where's my order?", wait=True, timeout=30)
print(result.output)

# Multi-turn with a conversation key
result = client.send_message("support-bot", "And the tracking number?",
                             conversation_key="slack:U01ABC", wait=True)

# Say where it came from: recorded as the run's origin
client.send_message("support-bot", "Hi", source="slack")

# Inspect a run
run = client.get_run(42)
events = client.get_events(42)
summary = client.run_summary(42)         # fixed-size account of the run, instead of events

# Retry, cancel or fork a run
new_run_id = client.retry_run(42)
cancelled = client.cancel_run(43)
fork = client.fork_run(42, 3, message="Try the other approach")   # fork.run_id, fork.agent_id

# Stream events as they happen
for event in client.stream("support-bot", "Research quantum computing"):
    if event.type == "completed":
        print(event.data.get("output", "")[:80])
        break
```

## Human-in-the-loop

An agent can call the built-in `ask_human` tool to pause and ask a question. The run parks with status `"waiting"` until someone answers, and survives a restart while parked.

```python
result = client.send_message("support-bot", "Book me a table", wait=True)

if result.is_waiting:
    print(result.waiting_for.question)      # "7pm or 8pm?"
    client.reply(result.run_id, "7pm")
```

`wait=True` returns as soon as the agent parks — it's waiting on you, so it won't progress on its own. Sending the agent another message answers the question too, which is usually what a chat or Slack client wants; `reply()` targets one specific run.

## Outcomes

Record how a run turned out, any time after it. The agent's history tools
see outcomes, so it can look up what worked.

```python
client.record_outcome(run_id, "performed", score=4.5, text="214 likes", key=f"post-{post_id}")
client.list_runs(outcome="performed")   # or "any", "none"
```

## Subagent lifecycle

```python
client.delete_subagent(7)                  # archive; runs stay (409 if a run is active)
client.delete_subagent(7, force=True)      # archive even with an active run
client.restore_subagent(7)                 # bring it back
client.get_subagent_status(7)              # process state, or {"status": "stopped", ...}
client.list_subagent_runs(7)               # that subagent's runs
```

## Tools

```python
tools = client.list_tools()               # {"data": [...], "meta": {...}}; meta explains an empty list
client.tools_health(days=30, subagent_id=7)   # per-tool calls, failures, latency; both args optional
```

## Run webhooks

The server POSTs run events (`run.waiting`, `run.completed`, `run.failed`, `run.superseded`) to your URL.

```python
hook = client.create_run_webhook("https://example.com/hook", events=["run.failed"], agent="support-bot")
hook["secret"]                             # shown once, in this response only: store it
client.list_run_webhooks()
client.get_run_webhook(hook["id"])
client.update_run_webhook(hook["id"], enabled=False)   # url, events, enabled
client.test_run_webhook(hook["id"])        # {"status": "delivered"}, or "rejected" / "unreachable"
client.delete_run_webhook(hook["id"])
```

## Connectors and connections

```python
client.list_connectors()                   # the connector kinds
conn = client.create_connection(
    "support", "slack", config={"channel": "C1"}, secrets={"token": "xoxb-..."}, agent="support-bot",
)                                          # secrets are write-only; optional: config, enabled, hosted, secrets, agent
client.list_connections()
client.get_connection(conn["id"])          # includes `bindings`
client.update_connection(conn["id"], enabled=False)   # name, config, enabled, hosted, secrets, agent
client.update_connection(conn["id"], agent="")        # "" or None: any agent may use it (all-agent key)
client.list_connection_messages(conn["id"], limit=20) # server default 50, clamped to 1..200
route = client.create_connection_route(conn["id"], "triage", agent="support-bot", match={"channel": "C1"})
client.delete_connection_route(conn["id"], route["id"])
client.delete_connection(conn["id"])
```

Leaving `agent` out of `update_connection` keeps who may use the connection; passing it, even as `""`, changes it.

## OAuth providers, grants and credentials

```python
prov = client.create_oauth_provider(
    preset="github", client_id="...", client_secret="...", agent="support-bot",
)                                          # client_secret is write-only (responses have client_secret_set)
client.list_oauth_providers()
client.get_oauth_provider(prov["id"])
client.update_oauth_provider(prov["id"], scopes=["repo"], client_secret="rotated")
client.update_oauth_provider(prov["id"], userinfo_url=None)  # null clears it; leaving it out keeps it
client.list_oauth_grants()                 # what people signed in with these apps
client.delete_oauth_grant(grant_id)        # revokes the grant
client.delete_oauth_provider(prov["id"])

cred = client.create_credential(
    "stripe", hosts=["api.stripe.com"], secret="sk_live_...", agent="support-bot",
)                                          # secret is write-only (responses have secret_set); kind: "secret" or "github_app"
client.list_credentials()
client.get_credential(cred["id"])
client.update_credential(cred["id"], hosts=["api.stripe.com"], secret="rotated")  # hosts, app_id, secret
client.delete_credential(cred["id"])
```

## Triggers, events and hooks

```python
trig = client.create_trigger(
    7, "nightly", "Run the report", cron="@daily", timezone="Europe/Oslo",
    post_to={"connection": "slack", "chat": "C1"},
)                                          # kind: "schedule" (default), "event" or "once"; the rest is optional
client.create_trigger(7, "on-push", "Handle it", kind="event", event="push.main", event_filter={"repo": "norns"})
client.create_trigger(7, "launch", "Announce it", kind="once", fire_at="2030-01-01T09:00:00Z")
client.list_triggers(subagent_id=7)        # the filter is optional
client.get_trigger(trig["id"])
client.update_trigger(trig["id"], enabled=False)      # name, kind, cron, timezone, event, event_filter, message, ...
client.update_trigger(trig["id"], post_to=None)       # null clears it; leaving it out keeps it
client.fire_trigger(trig["id"])            # {"status": "accepted", "run_id": 42}; 409 (raises) if the agent is busy
client.delete_trigger(trig["id"])

client.send_event("push.main", {"repo": "norns"})     # payload is optional
# {"status": "accepted", "event": "push.main", "fired": [...], "skipped": [...]}
client.list_events(event="push.main", limit=20)  # newest first, with deliveries; both optional, limit clamped to 1..200

hook = client.create_hook(
    7, "github", message_path="$.head_commit.message", signature_type="github", signing_secret="s3cret",
)                                          # signing_secret is write-only; the server makes hook["token"] and hook["path"]
client.list_hooks()
client.get_hook(hook["id"])
client.update_hook(hook["id"], signing_secret="rotated")   # name, message_path, conversation_key_path, signature_type, ...
client.update_hook(hook["id"], message_path=None)          # null clears it; leaving it out keeps it
client.delete_hook(hook["id"])
```

## Sessions, API keys and workers

```python
client.list_sessions(limit=50, archived=False, subagents=True)   # all optional; newest-updated first
client.get_session("sess-1")               # with messages and runs
client.update_session("sess-1", "Billing question")   # title is always sent; None (or blank) clears it
client.delete_session("sess-1")            # archives it; 409 (raises) if the latest run is active
client.delete_session("sess-1", force=True)
client.restore_session("sess-1")

# Account-wide admin: only a key over every agent may call these (else 403).
key = client.create_key("ci", {"kind": "api", "agents": "created"})
key["token"]                               # shown once, in this response only: store it
client.create_key("w1", {"kind": "worker", "gard_id": 3, "capabilities": ["llm", "tools"]})
client.list_keys()                         # name, scope, inserted_at; never tokens
client.delete_key("ci")                    # revoked by name; its next request is a 401
client.rotate_key("ci")                    # new token, shown once; the old one stops working
client.create_creator_key("ci")            # needs a key that mints creator keys (else 403); token shown once
client.list_creator_keys()                 # only the keys this key minted; never tokens
client.rotate_creator_key("ci")            # new token, shown once; its agents stay
client.get_creator_key("ci")               # the key with its spend per window
client.set_creator_key_caps("ci", daily_usd="5")  # None removes a cap; capped by its minted daily cap (else 422)
client.delete_creator_key("ci")            # revoked by name
client.list_workers()                      # the workers currently connected
```

## Run groups

A run group is a set of runs under one Agent (by id or name) that are listed,
capped and cancelled together.

```python
group = client.create_run_group("pls", name="nightly", budget_usd=25, metadata={"batch": 7})
client.list_run_groups("pls", status="open")    # status is optional
client.get_run_group("pls", group["id"])        # adds runs (counts by status), spent_usd, unpriced
client.update_run_group("pls", group["id"], budget_usd=50)   # null clears name/budget_usd; leaving it out keeps it
client.list_run_group_runs("pls", group["id"], status="running", limit=50)   # limit defaults to 100, at most 500
client.close_run_group("pls", group["id"])      # no new runs; runs under way finish
client.cancel_run_group("pls", group["id"])     # no new runs; runs under way are cancelled
```

## Goals

A goal is what one subagent works toward over many runs: a target, checks
that say it is done, an optional metric, milestones and a status note. While
it is active, the worker puts it in the subagent's prompt, and the subagent
gets `goal_read`, `goal_update` and `milestone_complete`.

```python
goal = client.create_goal(
    "goodhype", "growth-daily", "Reach 1,000 followers", "1,000 followers in 30 days.",
    metric={"name": "followers", "target": 1000}, budget_usd=150,
    milestones=[{"title": "First 100", "check": "followers >= 100"}],
)
client.update_goal("goodhype", goal["id"], status="paused")
client.goal_entries("goodhype", goal["id"], kind="note")
```

A goal can also name a `checker` subagent that grades each milestone's
evidence, hold milestones for a person (`"needs_approval": True`, then
`decide_milestone`), schedule a review (`review_cron`), and have a public
read-only page (`public=True`, with `public_tools` naming the tools whose
arguments and results it shows).

```python
client.update_goal("goodhype", goal["id"], checker="growth-checker",
                   review_cron="0 9 * * 1", review_timezone="America/Toronto",
                   public=True, public_tools=["x_post"])
client.decide_milestone("goodhype", goal["id"], milestone_id, True)
```

## Pause and spend caps

These act on the server's Agent (the app, e.g. `"pls"`), not one subagent.

```python
client.pause("pls")                     # cancels runs under way, holds new messages
client.resume("pls")                    # delivers what was held
client.set_spend_caps("pls", hourly_usd=2, daily_usd=20)   # None removes a cap
client.spend("pls")                     # this hour's and today's spend against the caps
```

Over a cap, the run fails with `budget_exceeded` and the Agent pauses until
the hour or day ends. Setting caps needs a key over every Agent.

## Agents

```python
client.list_agent_records()              # the Agents this key can see (archived=True for archived)
client.create_agent(name="Pls", slug="pls", workers="shared")
client.get_agent_record("pls")           # with its subagents
client.get_agent_definition("pls")       # latest definition version
client.list_agent_versions("pls")
client.delete_agent("pls")               # force=True archives despite a run under way
client.restore_agent("pls")              # un-archives; returns restored and skipped
```

## Tools

The `@tool` decorator infers JSON Schema from type hints. The docstring becomes the tool description the LLM sees.

```python
@tool
def lookup_customer(email: str) -> str:
    """Look up a customer by email."""
    customer = db.query("SELECT * FROM customers WHERE email = ?", email)
    return f"Found: {customer['name']} ({customer['plan']})"
```

Mark side-effecting tools so a call that is dispatched twice only happens
once:

```python
@tool(side_effect=True)
def charge_card(customer_id: str, amount: float) -> str:
    """Charge a credit card."""
    result = stripe.charges.create(customer=customer_id, amount=int(amount * 100))
    return f"Charged ${amount}: {result['id']}"
```

Norns names every side-effecting call with a key derived from the run, the
step and the tool call id, and re-dispatches the call if the result never
reached it — after a crash it has no way to know whether the charge went
through. The worker does: it keeps the result against the key and answers
the second dispatch from that, flagging it so the run's log records a
`tool_duplicate` rather than what looks like a second charge. The memory is
bounded (the last 512 keys) and kept on disk per worker id — under
`NORNS_STATE_DIR`, or a per-user directory in the system temp dir; set
`NORNS_STATE_DIR=""` to keep it in memory only — so it also covers the worker
itself dying and coming back under the same `NORNS_WORKER_ID`. It is
best-effort: for anything that must never happen twice, also pass the key on
to a provider that dedupes (most payment APIs take an idempotency key of their
own).

### Packs

Put related tools in a pack, and an agent can allow the whole pack by name
instead of listing each tool:

```python
@tool(pack="coding")
def open_pull_request(repo: str, branch: str) -> str:
    """Open a pull request."""
    ...

coding_tools = in_pack("coding", [provision_environment, start_coding_agent])

builder = Agent(name="builder", packs=["coding"], allowed_tools=["search"])
```

`packs` can name any worker's pack, not only this one's. Norns resolves it
each time it offers tools, so a tool added to the pack later reaches the
agent without a redeploy. Setting `packs` limits the agent to those packs
plus `allowed_tools`. A pack is a label only: calls still route by tool name.

Settings scope a pack per agent. Each call to a tool in the pack carries
that pack's settings, which the definition sets and the model can't:

```python
group = Agent(name="group-a", packs=["github"], settings={"github": {"repos": ["acme/web"]}})

@tool(pack="github")
def github_prs(repo: str) -> str:
    """List open pull requests."""
    if repo not in norns.tool_settings().get("repos", []):
        raise ValueError(f"{repo} is not one of this agent's repos")
    ...
```

### Tools-only workers

A `ToolWorker` serves tools and nothing else: no model calls, no agent
definitions. Use it for packs shared by several Agents, or tools that must
run on one machine:

```python
from norns import ToolWorker, in_pack

ToolWorker(url, api_key=key).run(in_pack("github", [github_prs]), worker_id="norns-tools", serve_agents="all")
```

Inside a call, `norns.current_agent_id()` says which Agent it serves.

Async handlers work too:

```python
@tool
async def fetch_page(url: str) -> str:
    """Fetch a web page."""
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            return await resp.text()
```

### Code mode

With code mode the model can write a short Python program that calls its
tools as functions, so "search, then read what matched" is one turn instead
of several:

```python
agent = Agent(name="assistant", tools=[...], load_tools="code")  # run_code in place of the tools
agent = Agent(name="assistant", tools=[...], code=True)          # run_code beside them
```

Programs run on a worker that serves `code_tool()`, in the
[Monty](https://github.com/pydantic/monty) sandbox: a subset of Python with
no files, network or environment. Install the extra and serve it:

```python
# pip install 'norns-sdk[code]'
from norns import ToolWorker, code_tool

ToolWorker(url, api_key=key).run([code_tool()], worker_id="code", serve_agents="all")
```

The tools a program calls still run where they always do. Each call pauses
the program, Norns runs it like any other call (policy, idempotency key,
credentials, the event log), and sends the program back to be replayed up
to the next call.

## Agent options

```python
agent = Agent(
    name="my-agent",
    model="claude-sonnet-5",
    system_prompt="You are helpful.",
    tools=[search, send_email],
    checkpoint_policy="on_tool_call",  # "every_step", "on_tool_call", "manual"
    context_window=20,
    max_steps=50,
    on_failure="retry_last_step",    # "stop" or "retry_last_step"
    max_tokens=8192,                 # ceiling on one response
    allowed_tools=["search"],        # offer only these of its tools (default: every tool)
    packs=["coding"],                # and every tool in these packs
    builtins=["ask_human"],          # only these Norns built-ins (default: all but ask_agent, publish)
    subagents={"mode": "disabled"},  # launch_agent / list_agents policy (default: open)
)
```

`max_tokens` is the ceiling on a single response, not on the history.
Leave it unset and the worker uses 8192; raise it for an agent whose
turns are long, such as one writing a whole file in a single turn. A
turn that reaches the ceiling comes back truncated — the run completes,
and the `llm_response` event carries `finish_reason: "length"` so a
client can say so.

### Several agents, one worker

`run()` also takes a list. Every agent is created or updated, and the
worker registers the union of their tools. A tool call is dispatched by
name, so two *different* tools sharing a name raise before the worker
connects; the same tool in several agents is fine.

```python
lead = Agent(
    name="lead",
    tools=[read_file, write_file],
    subagents={"mode": "allowlist", "allowed_agents": ["explore"], "max_depth": 1},
)
explore = Agent(
    name="explore",
    tools=[read_file],
    allowed_tools=["read_file"],
    subagents={"mode": "disabled"},
    subagent_conversation="per_launch",
)
norns.run([lead, explore])
```

An agent's `tools` are what the worker serves, not what the agent is
offered: Norns offers every tool registered in the tenant unless
`allowed_tools` narrows it, so set it on any agent that should see less.
Naming a tool that isn't in `tools` raises. Norns' built-ins (`ask_human`,
`wait`, `launch_agent`, `list_agents`, `inspect_run`, the `history_*` tools
and the `schedule` tools) are not in `allowed_tools`: every agent gets all
of them unless `builtins` names the ones it gets. `builtins=[]` gives it
none. Give an agent that talks to people other than its owner only what it
needs, since `inspect_run` and the history tools read every run of the
Agent. `ask_agent` and `publish` are the exceptions: an agent gets them only by naming them.

### Publishing events

An agent that names `publish` in `builtins` can announce an event without
knowing who listens. Its name gets the Agent's slug in front
(`publish(event="pr_waiting", payload={...})` from the `steward` Agent is
`steward.pr_waiting`). Any of the Agent's own subagents can subscribe with an
event trigger; another Agent needs a grant at the `events` door first:

```python
# steward lets pls subscribe to its events.
client.grant("steward", "pls", door="events")
client.create_trigger(manager_id, name="steward-prs", kind="event",
                      event="steward.pr_waiting",
                      message="[scheduled] {{repo}}: {{summary}} {{url}}")
```

A delivery to a busy conversation, or to a paused Agent or goal, waits and
is retried rather than dropped. `client.list_events()` shows the latest
events and where each one went; `client.send_event(name, payload)` publishes
one from outside.

### Asking another Agent

One Agent can ask another with `ask_agent`, at a door the other declares
and only once the other granted it:

```python
# Sam's Agent: a door, and permission for the family Agent to use it.
norns.run([sam, sam_family], realm="sam", doors={"family": "sam-family"})
client.grant("sam", "family", door="family")

# The family Agent's manager gets the built-in by naming it.
manager = Agent(name="family-manager", builtins=["ask_agent", "ask_human"], ...)
```

The asking run waits for the answer (default deadline 4 hours,
`deadline_minutes` up to 7 days). The result says `answered`, `declined`
(the door's run was cancelled), `no_grant`, `timed_out` or `failed`. In
the door's tools, `current_caller()` is the asking agent (`kind: "agent"`,
`via: "ask"`, `agent: "family"`), and `acting_for()` is whoever the asking
run acts for.

`subagents` governs the last two: `mode` is `"open"`, `"allowlist"` (with
`allowed_agents`) or `"disabled"`; `allow_list_agents` permits
`list_agents`; `max_depth` bounds nesting. `subagent_conversation` applies
when the agent is launched by another: `"per_launch"` starts a fresh
conversation each time, `"per_parent"` keeps one per parent conversation —
a launch while the previous one is still working tells the parent to wait.

For a chat agent, `input_policy="steer"` makes a message that arrives
while a reply is being worked on take over: that run is marked superseded
and never answers, and a new run answers everything unanswered. Messages
sent within `debounce_ms` (default 1500) of each other become one run.
`"interrupt"` stops the run and starts nothing; `"queue"` is the default.
`send_message(..., wait=True)` follows a superseded run to the run that took
over and returns that one (`result.run_id`). Several sends can end on the same
run, so a chat handler that waits per message should post each run's answer
once, keyed by `run_id`.

LLM tasks carry the model name, not the agent, so agents whose `model` has
no `provider/` prefix must share one `llm_provider`. Prefix the model
(`"openai/gpt-4o"`) to mix providers.

### One app, one definition

On the server an app (Fulla, GoodHype) is an **Agent**, and each `Agent`
here is one of its **subagents**. Pass `realm` (the server Agent's slug; the
argument keeps its old name) and the list is pushed as that Agent's whole
definition in one call (`PUT /api/v2/agents/:agent`), instead of one by one.
A push that changes something becomes the Agent's next version (with a diff the dashboard shows); agents an earlier
push declared and this one leaves out are archived. `channels` names the
ways in and the agents each reaches; agents built from one pattern share a
`family`, and the dashboard folds them.

```python
groups = [Agent(name=f"fulla-group-{g.id}", system_prompt=g.prompt, family="fulla-group") for g in groups]
norns.run([fulla, reminder, *groups], realm="fulla",
          channels={"signal": ["fulla", *[g.name for g in groups]]})
```

The server works out each subagent's role (entry point or helper) from
channels and launches. A helper that your own code starts with a message,
not a `launch_agent` call, looks like an entry point; pin it with
`role="subagent"` (or `"entry_point"`). `purpose` is a one-line description
for the dashboard. Left out, both keep whatever the server has.

`NornsClient.define(realm, agents, channels=...)` does the same push
without running a worker.

### What started a run

When a tool handler calls `send_message`, the new run records the run whose
tool call sent it, so the dashboard can show the whole request as one story.
Nothing to pass: `norns.current_run_id()` holds the serving run while a
handler runs, and `send_message` reads it. Pass `origin_run_id` to name
another run.

### Who a run acts for

`norns.current_caller()` is who the serving run acts for, stamped by the
server from what it verified (the API key, the channel sender, the trigger,
or the parent run), never from a field a client filled in:

```python
{"kind": "person", "id": "slack-acme:U123", "name": "Dana", "via": "channel",
 "connection": "slack-acme", "channel": "general", "shared": True}
```

Kinds are `person`, `agent`, `trigger` and `api`. A sub-agent's run is an
`agent` caller whose `for` is the caller its parent acted for;
`norns.acting_for()` follows it.

Let the server keep tools away from the wrong callers with `owners` and
`caller_rules`. Personal tools, for the owner only and never in a shared
channel:

```python
Agent(
    name="pls",
    tools=[gmail_search, calendar_list, web_search],
    owners=["person:slack-acme:U123"],
    caller_rules=[{"tools": ["gmail_*", "calendar_*"], "callers": ["owner", "trigger"], "shared": False}],
)
```

A refused tool is not offered to the model, and a call to it is denied.
Needs Norns with run callers (norns PR 125).

### Secrets your tools use without holding them

Keep an API secret in Norns as a credential (dashboard: Credentials, or
`POST /api/v2/credentials`) with the hosts it may be sent to. Name it on the
agent, and each tool call gets a short-lived stand-in for it. Put the
stand-in where the secret would go and send the request through the
gateway; Norns swaps the real secret in on the way out:

```python
import httpx
import norns

@norns.tool
def open_issue(repo: str, title: str) -> str:
    """Open a GitHub issue."""
    r = httpx.post(
        norns.gateway_url("api.github.com", f"/repos/{repo}/issues"),
        headers={"Authorization": f"Bearer {norns.credential('github')}"},
        json={"title": title},
    )
    return r.text

Agent(name="coder", tools=[open_issue], credentials=["github"])
```

`norns.credential(name)` is None when the agent doesn't name it or its
Agent may not use it. Stand-ins expire with the tool call and work only
against the credential's hosts; every call is logged on the run.

An OAuth credential (`oauth_provider: "google"`) stands for the token of
whoever the run acts for: each person signs their own account in. Declare it
on the tool, `@norns.tool(credentials=["gmail"])`, and when that person
hasn't signed in yet Norns asks them with a sign-in link before calling the
tool, then carries on once they have.

## Connections

A connection (a Slack workspace, a Telegram bot) is set up once in Norns, on
the Connections page or `POST /api/v2/connections`, and an Agent routes its
messages by naming it in a channel:

```python
norns.run(
    agents, realm="mimir",
    channels=[{"name": "slack", "connection": "deeptree-slack",
               "subagent": "mimir-agent", "match": {"mention": True}}],
)
```

Norns starts the runs and sends replies and `ask_human` questions back. The
listener runs in a gateway: any worker that serves connectors. Run one on
its own, or pass `connectors=[...]` to `run`:

```python
from norns.connectors.slack import SlackConnector   # pip install norns-sdk[slack]

Norns(url, api_key=key).run_gateway([SlackConnector()])
```

Write your own by subclassing `norns.connectors.Connector` with `listen`
(hold the listener, `await conn.emit(Inbound(...))`) and `send`. See
`norns/connectors/__init__.py` and Norns's `docs/connections.md`.

## Serverless workers

A worker that sleeps between jobs (a function, a container that scales to
zero) is declared once and Norns wakes it with a signed request to its
`wake_url`. These calls need a key over every agent:

```python
client = NornsClient(url, api_key=admin_key)
worker = client.create_serverless_worker(
    "report-fn", "https://fn.example.com/wake",
    tools=[{"name": "report", "description": "Build the report",
            "input_schema": {"type": "object"}}],
)
secret = worker["secret"]   # shown once: store it to verify the wake signature

client.list_serverless_workers()                 # listed here, not in list_workers()
client.wake_serverless_worker(worker["id"])      # queued; it connects shortly after
client.delete_serverless_worker(worker["id"])
```

## Docs

- [Messaging client design](docs/messaging-client-design.md)
- [Remaining work](docs/remaining-work.md)

## License

MIT
