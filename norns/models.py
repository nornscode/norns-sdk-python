"""Response models for the Norns client."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WaitingFor:
    """The question a run is parked on, when its status is "waiting".

    Answer it with ``client.reply()``, or by sending the agent a normal
    message — a message to a parked agent is treated as the answer.
    """

    question: str
    tool_call_id: str
    asked_at: str | None = None

    @classmethod
    def from_dict(cls, data: dict | None) -> WaitingFor | None:
        """Build from a run payload's ``waiting_for`` object. ``None`` passes through."""
        if not data:
            return None
        return cls(
            question=data["question"],
            tool_call_id=data["tool_call_id"],
            asked_at=data.get("asked_at"),
        )


@dataclass
class RunResponse:
    run_id: int
    status: str
    output: str | None
    agent_id: int
    conversation_id: int | None
    trigger_type: str
    inserted_at: str
    waiting_for: WaitingFor | None = None
    # Set when a newer message took over (input policy "steer"): the run that
    # will answer instead. None under "interrupt", or for any other run.
    superseded_by_run_id: int | None = None
    # Who the run acts for, as the server verified it (see current_caller()).
    # Empty for runs from servers that predate callers.
    caller: dict = field(default_factory=dict)
    # How the run turned out, oldest first (see NornsClient.record_outcome).
    outcomes: list[dict] = field(default_factory=list)

    @property
    def is_waiting(self) -> bool:
        """Whether the run is parked on an ``ask_human`` question."""
        return self.status == "waiting"


@dataclass
class ForkResult:
    """A forked run (see NornsClient.fork_run)."""

    run_id: int
    # The subagent the fork runs under: the original's, or a new variant when
    # fork_run() overrode the system prompt or model.
    agent_id: int
    run: RunResponse


@dataclass
class EventResponse:
    id: int
    sequence: int
    event_type: str
    payload: dict
    source: str
    inserted_at: str


@dataclass
class AgentResponse:
    id: int
    name: str
    status: str
    model: str
    mode: str
    system_prompt: str
    max_steps: int


@dataclass
class ConversationResponse:
    id: int
    agent_id: int
    key: str
    message_count: int
    token_estimate: int


@dataclass
class MessageResult:
    run_id: int
    status: str
    output: str | None
    conversation_key: str | None
    waiting_for: WaitingFor | None = None

    @property
    def is_waiting(self) -> bool:
        """Whether the agent is parked on a question rather than finished."""
        return self.status == "waiting"

    @property
    def is_superseded(self) -> bool:
        """Interrupted by a newer message (input policy interrupt): no answer."""
        return self.status == "superseded"


@dataclass
class StreamEvent:
    type: str
    data: dict
