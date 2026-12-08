"""HTTP/JSON-RPC 2.0 client for discovering and delegating tasks to remote A2A agents."""

import asyncio
from typing import Any, Dict, Optional
from uuid import uuid4

import httpx

from .protocol import A2AMessage, A2ATask, AgentCard, DataPart, TaskState, TextPart


class RemoteA2AClient:
    """Async client for communicating with remote A2A-compliant agents."""

    def __init__(
        self,
        timeout: float = 120.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.timeout = timeout
        self.transport = transport

    def _create_http_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, transport=self.transport)

    async def fetch_agent_card(self, base_url: str) -> AgentCard:
        """Fetch and validate an AgentCard from a remote A2A server."""
        root = base_url.rstrip("/")
        async with self._create_http_client() as client:
            for path in ("/.well-known/agent.json", "/.well-known/agent-card.json"):
                resp = await client.get(f"{root}{path}")
                if resp.status_code == 200:
                    return AgentCard.model_validate(resp.json())
            resp.raise_for_status()
            raise RuntimeError(f"Failed to fetch AgentCard from {root}")

    async def _rpc_call(self, rpc_url: str, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": uuid4().hex[:8],
            "method": method,
            "params": params,
        }
        async with self._create_http_client() as client:
            resp = await client.post(rpc_url, json=payload)
            resp.raise_for_status()
            body = resp.json()

        if body.get("error"):
            err = body["error"]
            raise RuntimeError(f"A2A JSON-RPC error {err.get('code')}: {err.get('message')}")
        return body.get("result") or {}

    async def send_message(
        self,
        rpc_url: str,
        text: str,
        data: Optional[Dict[str, Any]] = None,
        context_id: Optional[str] = None,
        blocking: bool = True,
        poll_interval: float = 0.25,
        max_polls: int = 40,
    ) -> A2ATask:
        """Send a message/send JSON-RPC request and optionally poll until completion."""
        parts: list = [TextPart(text=text)]
        if data:
            parts.append(DataPart(data=data))

        message = A2AMessage(role="user", parts=parts)
        params: Dict[str, Any] = {
            "message": message.model_dump(),
            "blocking": blocking,
        }
        if context_id:
            params["contextId"] = context_id

        result = await self._rpc_call(rpc_url, "message/send", params)
        task = A2ATask.model_validate(result)

        polls = 0
        while task.status.state in (TaskState.SUBMITTED, TaskState.WORKING) and polls < max_polls:
            await asyncio.sleep(poll_interval)
            task = await self.get_task(rpc_url, task.taskId)
            polls += 1

        return task

    async def get_task(self, rpc_url: str, task_id: str) -> A2ATask:
        """Retrieve the current status and artifacts of an A2A task."""
        result = await self._rpc_call(rpc_url, "tasks/get", {"taskId": task_id})
        return A2ATask.model_validate(result)

    async def list_tasks(
        self, rpc_url: str, context_id: Optional[str] = None
    ) -> list[A2ATask]:
        """List tasks stored on the remote A2A server."""
        params = {"contextId": context_id} if context_id else {}
        result = await self._rpc_call(rpc_url, "tasks/list", params)
        return [A2ATask.model_validate(t) for t in result.get("tasks", [])]

    async def cancel_task(self, rpc_url: str, task_id: str) -> A2ATask:
        """Cancel an active task on the remote A2A server."""
        result = await self._rpc_call(rpc_url, "tasks/cancel", {"taskId": task_id})
        return A2ATask.model_validate(result)
