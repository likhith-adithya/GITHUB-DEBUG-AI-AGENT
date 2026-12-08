"""Pydantic models for the Agent2Agent (A2A) JSON-RPC 2.0 protocol."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TaskState(str, Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class AgentCapabilities(BaseModel):
    streaming: bool = False
    pushNotifications: bool = False
    stateTransitionHistory: bool = True


class AgentInterface(BaseModel):
    url: str
    protocolBinding: str = "JSONRPC"
    protocolVersion: str = "1.0"


class AgentSkill(BaseModel):
    id: str
    name: str
    description: str
    tags: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)


class AgentCard(BaseModel):
    name: str
    description: str
    version: str = "0.1.0"
    supportedInterfaces: List[AgentInterface] = Field(default_factory=list)
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    defaultInputModes: List[str] = Field(default_factory=lambda: ["text/plain", "application/json"])
    defaultOutputModes: List[str] = Field(default_factory=lambda: ["text/plain"])
    skills: List[AgentSkill] = Field(default_factory=list)


class TextPart(BaseModel):
    kind: Literal["text"] = "text"
    text: str


class DataPart(BaseModel):
    kind: Literal["data"] = "data"
    data: Dict[str, Any] = Field(default_factory=dict)


MessagePart = Union[TextPart, DataPart]


class A2AMessage(BaseModel):
    messageId: str = Field(default_factory=lambda: f"msg-{uuid4().hex[:12]}")
    role: Literal["user", "agent"] = "user"
    parts: List[MessagePart] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TaskStatus(BaseModel):
    state: TaskState
    message: Optional[str] = None
    timestamp: str = Field(default_factory=utc_now_iso)


class Artifact(BaseModel):
    artifactId: str = Field(default_factory=lambda: f"artifact-{uuid4().hex[:12]}")
    name: Optional[str] = None
    parts: List[MessagePart] = Field(default_factory=list)


class A2ATask(BaseModel):
    kind: Literal["task"] = "task"
    taskId: str = Field(default_factory=lambda: f"task-{uuid4().hex[:12]}")
    contextId: str = Field(default_factory=lambda: f"ctx-{uuid4().hex[:12]}")
    status: TaskStatus
    artifacts: List[Artifact] = Field(default_factory=list)
    history: List[A2AMessage] = Field(default_factory=list)


class JsonRpcRequest(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    method: str
    id: Union[str, int, None] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class JsonRpcError(BaseModel):
    code: int
    message: str
    data: Optional[Any] = None


class JsonRpcResponse(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: Union[str, int, None] = None
    result: Optional[Any] = None
    error: Optional[JsonRpcError] = None
