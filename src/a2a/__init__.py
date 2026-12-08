"""Standard Agent2Agent (A2A) protocol support (JSON-RPC 2.0, server, and client)."""

from .client import RemoteA2AClient
from .protocol import (
    A2AMessage,
    A2ATask,
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Artifact,
    DataPart,
    JsonRpcError,
    JsonRpcRequest,
    JsonRpcResponse,
    TaskState,
    TaskStatus,
    TextPart,
)
from .server import A2AServer, build_default_agent_card

__all__ = [
    "A2AMessage",
    "A2AServer",
    "A2ATask",
    "AgentCapabilities",
    "AgentCard",
    "AgentInterface",
    "AgentSkill",
    "Artifact",
    "DataPart",
    "JsonRpcError",
    "JsonRpcRequest",
    "JsonRpcResponse",
    "RemoteA2AClient",
    "TaskState",
    "TaskStatus",
    "TextPart",
    "build_default_agent_card",
]
