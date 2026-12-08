import asyncio
import json

import httpx
import pytest

from src.a2a.client import RemoteA2AClient
from src.a2a.protocol import A2AMessage, TaskState, TextPart
from src.a2a.server import A2AServer


class A2AInProcessTransport(httpx.AsyncBaseTransport):
    """Routes httpx requests directly to an A2AServer without binding OS sockets."""

    def __init__(self, server: A2AServer):
        self.server = server

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        status_code, payload = await self.server.handle_http_request(
            request.method, request.url.path, request.content
        )
        return httpx.Response(status_code, json=payload)


@pytest.mark.asyncio
async def test_a2a_server_discovery_and_blocking_message():
    """A2AServer should expose AgentCard at /.well-known/agent.json and handle message/send."""

    async def handler(message: A2AMessage, context_id: str) -> str:
        text = "".join(p.text for p in message.parts if isinstance(p, TextPart))
        return f"Processed [{context_id}]: {text}"

    server = A2AServer(task_handler=handler, host="127.0.0.1", port=8080)
    client = RemoteA2AClient(transport=A2AInProcessTransport(server))

    card = await client.fetch_agent_card(server.base_url)
    assert card.name == "DEBUG AI AGENT"
    assert len(card.skills) == 3

    rpc_url = card.supportedInterfaces[0].url
    task = await client.send_message(rpc_url, text="Audit repo", context_id="ctx-test-1")
    assert task.status.state == TaskState.COMPLETED
    assert task.contextId == "ctx-test-1"
    assert task.artifacts[0].parts[0].text == "Processed [ctx-test-1]: Audit repo"

    listed = await client.list_tasks(rpc_url, context_id="ctx-test-1")
    assert len(listed) == 1
    assert listed[0].taskId == task.taskId
    await server.stop()


@pytest.mark.asyncio
async def test_a2a_server_non_blocking_poll_and_cancel():
    """Non-blocking message/send should support polling via tasks/get and cancellation via tasks/cancel."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_handler(message: A2AMessage, context_id: str) -> str:
        started.set()
        await release.wait()
        return "done"

    server = A2AServer(task_handler=slow_handler, host="127.0.0.1", port=8080)
    transport = A2AInProcessTransport(server)
    client = RemoteA2AClient(transport=transport)
    rpc_url = f"{server.base_url}/a2a/jsonrpc"

    try:
        async with httpx.AsyncClient(transport=transport) as http:
            resp = await http.post(
                rpc_url,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "message/send",
                    "params": {
                        "blocking": False,
                        "message": {"role": "user", "parts": [{"kind": "text", "text": "slow"}]},
                    },
                },
            )
        task_id = resp.json()["result"]["taskId"]
        await started.wait()

        fetched = await client.get_task(rpc_url, task_id)
        assert fetched.status.state == TaskState.WORKING

        canceled = await client.cancel_task(rpc_url, task_id)
        assert canceled.status.state == TaskState.CANCELED
    finally:
        release.set()
        await server.stop()


@pytest.mark.asyncio
async def test_a2a_server_jsonrpc_error_codes_and_404():
    """Malformed JSON, unknown methods, missing tasks, and unknown paths should return expected errors."""

    async def noop(message: A2AMessage, context_id: str) -> str:
        return "ok"

    server = A2AServer(task_handler=noop, host="127.0.0.1", port=8080)
    transport = A2AInProcessTransport(server)
    rpc_url = f"{server.base_url}/a2a/jsonrpc"

    async with httpx.AsyncClient(transport=transport) as http:
        parse_err = await http.post(rpc_url, content=b"{bad json")
        assert parse_err.json()["error"]["code"] == -32700

        method_err = await http.post(
            rpc_url, json={"jsonrpc": "2.0", "id": 2, "method": "unknown/method", "params": {}}
        )
        assert method_err.json()["error"]["code"] == -32601

        param_err = await http.post(
            rpc_url,
            json={"jsonrpc": "2.0", "id": 3, "method": "tasks/get", "params": {"taskId": "none"}},
        )
        assert param_err.json()["error"]["code"] == -32602

        not_found = await http.get(f"{server.base_url}/missing")
        assert not_found.status_code == 404

    # Also exercise HTTP wire parsing over StreamReader/StreamWriter
    reader = asyncio.StreamReader()
    payload = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tasks/list", "params": {}}).encode()
    reader.feed_data(
        f"POST /a2a/jsonrpc HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
        + payload
    )
    reader.feed_eof()

    written = bytearray()

    class DummyWriter:
        def write(self, data: bytes):
            written.extend(data)

        async def drain(self):
            pass

        def close(self):
            pass

        async def wait_closed(self):
            pass

    await server._handle_connection(reader, DummyWriter())
    assert b"HTTP/1.1 200 OK" in bytes(written)
    assert b'"tasks": []' in bytes(written)
    await server.stop()
