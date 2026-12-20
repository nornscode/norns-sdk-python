"""Norns SDK — Python client for the Norns durable agent runtime."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("norns-sdk")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

from norns.agent import Agent, in_pack, tool
from norns.client import (
    GardDestroyed,
    JoinError,
    KeyRevoked,
    Norns,
    NornsClient,
    acting_for,
    credential,
    current_agent_id,
    current_caller,
    current_idempotency_key,
    current_run_id,
    current_subagent_id,
    gateway_url,
    tool_settings,
)
from norns.toolworker import ToolWorker
from norns.code import code_tool
from norns.models import (
    AgentResponse,
    ConversationResponse,
    EventResponse,
    MessageResult,
    ForkResult,
    RunResponse,
    StreamEvent,
    WaitingFor,
)

__all__ = [
    "__version__",
    "Norns",
    "NornsClient",
    "ToolWorker",
    "Agent",
    "tool",
    "in_pack",
    "code_tool",
    "acting_for",
    "current_caller",
    "current_run_id",
    "current_agent_id",
    "current_subagent_id",
    "current_idempotency_key",
    "tool_settings",
    "credential",
    "gateway_url",
    "GardDestroyed",
    "JoinError",
    "KeyRevoked",
    "AgentResponse",
    "ConversationResponse",
    "EventResponse",
    "MessageResult",
    "ForkResult",
    "RunResponse",
    "StreamEvent",
    "WaitingFor",
]
