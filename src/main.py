"""
AI Code Debugger Agent — Main Entry Point

Orchestrates the LLM, GitHub tools, and A2A protocol server/client to debug code,
audit security, and review repositories.
"""

import argparse
import asyncio

from src.a2a.protocol import A2AMessage, DataPart, TextPart
from src.a2a.server import A2AServer
from src.cli import select_llm_configuration
from src.core.agent import AIEngineerAgent
from src.core.llm import LLMClient
from src.tools.a2a import A2ADebugToolClient
from src.tools.github import GitHubClient


async def run_interactive_cli():
    """Run the interactive CLI REPL."""
    select_llm_configuration()

    llm_client = LLMClient()
    github_client = GitHubClient()
    a2a_client = A2ADebugToolClient()

    agent = AIEngineerAgent(llm_client=llm_client, tools_clients=[github_client, a2a_client])

    try:
        await agent.setup()

        print("\n" + "=" * 60)
        print("  🐛 AI Code Debugger Agent")
        print("  Type your query, 'clear' to reset chat, or 'quit' to exit")
        print("=" * 60)

        while True:
            try:
                query = input("\nDeveloper Query > ")
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            cmd = query.strip().lower()
            if cmd in ["quit", "exit"]:
                print("Goodbye!")
                break
            if cmd in ["clear", "reset"]:
                agent.reset_history()
                print("Conversation history cleared.")
                continue
            if not cmd:
                continue

            await agent.process_user_query(query)
    finally:
        await agent.teardown()


async def run_a2a_server(host: str, port: int):
    """Run the standard A2A HTTP/JSON-RPC 2.0 server."""
    llm_client = LLMClient()
    github_client = GitHubClient()
    a2a_client = A2ADebugToolClient()
    agent = AIEngineerAgent(llm_client=llm_client, tools_clients=[github_client, a2a_client])

    await agent.setup()

    async def handle_task(message: A2AMessage, context_id: str) -> str:
        has_repo_data = any(
            isinstance(part, DataPart) and "owner" in part.data and "repo" in part.data
            for part in message.parts
        )
        if has_repo_data:
            return await a2a_client.handle_a2a_message(message, context_id)
        text = "\n".join(p.text for p in message.parts if isinstance(p, TextPart)).strip()
        return await agent.process_user_query(text or "Hello")

    server = A2AServer(task_handler=handle_task, host=host, port=port)
    await server.start()
    print(f"[A2A Server] Listening on {server.base_url}")
    print(f"[A2A Server] Agent Card: {server.base_url}/.well-known/agent.json")
    print(f"[A2A Server] JSON-RPC:   {server.base_url}/a2a/jsonrpc")

    try:
        await server.serve_forever()
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        await server.stop()
        await agent.teardown()


def parse_args():
    parser = argparse.ArgumentParser(description="DEBUG AI AGENT CLI & A2A Server")
    parser.add_argument(
        "--a2a-server",
        action="store_true",
        help="Start the standard A2A HTTP/JSON-RPC 2.0 server instead of the interactive CLI.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="A2A server bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="A2A server bind port (default: 8080)")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.a2a_server:
        asyncio.run(run_a2a_server(host=args.host, port=args.port))
    else:
        asyncio.run(run_interactive_cli())


if __name__ == "__main__":
    main()
