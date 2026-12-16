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
    current_caller,
    current_run_id,
    gateway_url,
)
from norns.models import (
    AgentResponse,
    ConversationResponse,
    EventResponse,
    MessageResult,
    RunResponse,
    StreamEvent,
    WaitingFor,
)

__all__ = [
    "__version__",
    "Norns",
    "NornsClient",
    "Agent",
    "tool",
    "in_pack",
    "acting_for",
    "current_caller",
    "current_run_id",
    "credential",
    "gateway_url",
    "GardDestroyed",
    "JoinError",
    "KeyRevoked",
    "AgentResponse",
    "ConversationResponse",
    "EventResponse",
    "MessageResult",
    "RunResponse",
    "StreamEvent",
    "WaitingFor",
]
