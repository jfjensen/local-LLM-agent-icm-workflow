"""
Stage 4: the agent (full), unchanged in spirit from Part 6
====================================================
This is the same multi-server agent as Part 6 (search plus the browser
reader, tab, and action tools). Part 7 does not change what the agent
can do. It changes where the agent's context comes from.

Two small things are different from Part 6:

  1. The per-turn logic (initial model call, then the tool loop) is
     factored out of the interactive loop into `Agent.run_turn()`, so
     the ICM workflow runner can drive a single turn the same way the
     chat loop does.
  2. The system prompt is no longer forced to be the module-level
     SYSTEM_PROMPT. If `agent.system_text` is set, the agent uses that
     instead. The workflow runner sets it per stage, from files. The
     interactive `chat()` leaves it as the default below, so the agent
     still behaves exactly as it did in Part 6 when you run it by hand.

Run the interactive agent:
    mcp-agent-stage4

Run the ICM workflow (see workflow.py):
    mcp-workflow-stage4
"""

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from datetime import datetime
import logging
from typing import Any

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_browser_config import (
    MODEL_NAME,
    MODEL_TEMPERATURE,
    MODEL_THINKING,
    HISTORY_DIR,
    MAX_TOOL_RESULT_CHARS,
    ACTION_TOOL_STYLE,
    MAX_TOOL_ITERATIONS,
    REPEAT_CALL_LIMIT,
)

log = logging.getLogger(__name__)

if not os.path.exists(HISTORY_DIR):
    os.makedirs(HISTORY_DIR)

# --- The default interactive system prompt (same as Part 6) ----------------
# When you run `mcp-agent-stage4` this is the system prompt. The ICM workflow
# runner overrides it per stage via `agent.system_text`, so this default only
# applies to the hand-driven chat loop.

SYSTEM_PROMPT = """You are an assistant with access to two MCP servers:

  - search-server provides `search-server_search(query, max_results)`: a
    web search via a local SearXNG instance. Returns URLs with titles
    and snippets.
  - browser-server provides reader tools, a persistent-tab lifecycle, and
    action tools. The reader tools (fetch_snippet, fetch_urls,
    fetch_structure, extract, summarize) each return a small, purposeful
    slice of a page rather than the raw snapshot. The tab tools (open_tab,
    read_tab, summarize_tab, extract_tab, close_tab) let you read and act
    on a page you navigated to. The action tools (click, type_into,
    press_key, select_option) interact with elements by their [eN] ref.

For purely timeless questions (math, definitions, syntax, well-established
historical facts), answer directly without using any tool. Otherwise, when
a question needs looking something up, start with `search-server_search`,
then read the most promising URL with a browser-server tool, then answer
from what you read and cite the URL.
"""


class Agent:
    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.history_file = os.path.join(HISTORY_DIR, f"{self.session_id}.json")
        self.messages: list[dict[str, Any]] = []
        self.mcp_sessions: dict[str, ClientSession] = {}
        self.mcp_tools_by_server: dict[str, list[Any]] = {}
        self._tool_to_server: dict[str, str] = {}
        self.ollama_tools: list[dict] = []
        self._exit_stack = AsyncExitStack()
        # Part 7: when set, this replaces SYSTEM_PROMPT for this agent. The
        # workflow runner assembles it from the stage's context files.
        self.system_text: str | None = None
        # Part 7: when True, a turn cut short by the stuck-loop guard or the
        # iteration cap ends with one final tool-free synthesis call instead
        # of a canned apology, so a stage still writes real output. The
        # interactive chat leaves this False to keep Part 6 behavior.
        self.synthesize_on_stop: bool = False

    async def connect(self, name: str, command: str, args: list[str]):
        params = StdioServerParameters(command=command, args=args)
        read, write = await self._exit_stack.enter_async_context(stdio_client(params))
        session = await self._exit_stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        tools = (await session.list_tools()).tools
        self.mcp_sessions[name] = session
        self.mcp_tools_by_server[name] = tools

        for t in tools:
            prefixed = f"{name}_{t.name}"
            self._tool_to_server[prefixed] = name

        log.info("connected to %r; tools: %s", name, [t.name for t in tools])

    def rebuild_ollama_tools(self, allowed: dict[str, set[str] | None] | None = None):
        """Flatten the connected servers' tools into the list passed to the
        model. If `allowed` is given, expose only the named tools per server
        (a value of None for a server means all its tools). This is the
        tool-scoping mechanism: a stage sees only the tools its contract
        declares, so it cannot wander into tools it does not need.

        The prefixed-name -> server map is rebuilt to match, so a tool that
        is not exposed is also not callable (it comes back as Unknown tool)."""
        out = []
        self._tool_to_server = {}
        for server_name, tools in self.mcp_tools_by_server.items():
            allow_set = allowed.get(server_name) if allowed else None
            for tool in tools:
                if allow_set is not None and tool.name not in allow_set:
                    continue
                prefixed = f"{server_name}_{tool.name}"
                self._tool_to_server[prefixed] = server_name
                out.append({
                    "type": "function",
                    "function": {
                        "name": prefixed,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema,
                    },
                })
        self.ollama_tools = out

    def build_messages_for_model(self) -> list[dict[str, Any]]:
        system = self.system_text if self.system_text is not None else SYSTEM_PROMPT
        return [{"role": "system", "content": system}] + self.messages

    async def close(self):
        await self._exit_stack.aclose()

    def save_history(self):
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(self.messages, f, indent=4, default=str)

    async def handle_tools(self, tool_calls, depth: int = 0, recent=None) -> dict:
        # `recent` is the running list of (signature, errored) for the calls
        # made in this user turn. It lets us notice a small model that is
        # stuck repeating one failing call, which is the usual shape of a
        # runaway loop. `depth` caps the total number of tool rounds so the
        # chain can never run forever even if the repeats are not identical.
        if recent is None:
            recent = []
        for tool in tool_calls:
            prefixed_name = tool.function.name
            args = tool.function.arguments or {}
            signature = prefixed_name + ":" + json.dumps(args, sort_keys=True, default=str)

            server_name = self._tool_to_server.get(prefixed_name)
            if not server_name:
                text = f"Unknown tool: {prefixed_name}"
            else:
                real_name = prefixed_name[len(server_name) + 1:]
                session = self.mcp_sessions[server_name]
                try:
                    result = await session.call_tool(real_name, args)
                    text = ""
                    for block in result.content:
                        if hasattr(block, "text"):
                            text += block.text
                except Exception as e:
                    text = f"Tool error on {server_name}: {e}"

            # A tool "errored" if the call raised, or the server returned one
            # of our own error strings, or MCP rejected the arguments. We use
            # this only to detect a stuck loop, so a loose check is fine.
            errored = (text.startswith("Tool error")
                       or text.startswith("Error executing tool")
                       or text.startswith("Error:")
                       or "validation error" in text)
            recent.append((signature, errored))

            if len(text) > MAX_TOOL_RESULT_CHARS:
                head = MAX_TOOL_RESULT_CHARS // 2 - 100
                text = text[:head] + "\n...[TRUNCATED]...\n" + text[-head:]
            log.debug("tool result (%d chars): %s",
                      len(text),
                      text[:300].replace("\n", " ") + ("..." if len(text) > 300 else ""))
            self.messages.append({"role": "tool", "content": text})

        # Stuck-loop guard: if the last REPEAT_CALL_LIMIT calls share the
        # same signature, the model is spinning on one call without making
        # progress. This catches both a failing call it cannot fix and a
        # successful call it keeps re-issuing (re-reading the same page with
        # the same question, the shape we saw a 9B fall into). Stop either
        # way, and let _finalize decide whether to synthesize or report.
        if len(recent) >= REPEAT_CALL_LIMIT:
            tail = recent[-REPEAT_CALL_LIMIT:]
            same = all(sig == tail[0][0] for sig, _ in tail)
            if same:
                log.warning("stopping: same tool call repeated %d times: %s",
                            REPEAT_CALL_LIMIT, tail[0][0])
                return await self._finalize(
                    "I stopped because the same tool call repeated without making "
                    "progress.")

        # Ask the model what to do next. It may either continue the chain
        # by calling more tools, or produce a final natural-language answer.
        resp = ollama.chat(
            model=MODEL_NAME,
            messages=self.build_messages_for_model(),
            tools=self.ollama_tools,
            options={"temperature": MODEL_TEMPERATURE},
            think=MODEL_THINKING,
        )
        msg = resp["message"]

        # If the model wants more tool calls, recurse so the chain can
        # continue. The depth cap is what makes "continue indefinitely"
        # safe: a turn may run at most MAX_TOOL_ITERATIONS rounds before
        # the agent stops and reports back, so a runaway can never hang.
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            if depth + 1 >= MAX_TOOL_ITERATIONS:
                log.warning("stopping: reached the tool-call limit (%d) for this turn",
                            MAX_TOOL_ITERATIONS)
                return await self._finalize(
                    f"I stopped after {MAX_TOOL_ITERATIONS} tool calls without "
                    "reaching a final answer, to avoid running on.")
            for tc in msg.tool_calls:
                log.debug("chained tool call: %s(%s)",
                          tc.function.name, tc.function.arguments)
            self.messages.append({"role": "assistant", "tool_calls": msg.tool_calls})
            return await self.handle_tools(msg.tool_calls, depth + 1, recent)

        content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")

        # Smaller models occasionally produce an empty turn after a tool
        # result. Nudge them once to either continue or finalize.
        log.debug("post-tool content preview: %r", content[:200])
        if not content.strip():
            log.debug("empty response after tool; nudging the model")
            self.messages.append({
                "role": "user",
                "content": "Based on the tool result above, either call another tool to continue, or give the user a final answer. Do not respond with empty text.",
            })
            resp = ollama.chat(
                model=MODEL_NAME,
                messages=self.build_messages_for_model(),
                tools=self.ollama_tools,
                options={"temperature": MODEL_TEMPERATURE},
                think=MODEL_THINKING,
            )
            msg = resp["message"]
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                self.messages.append({"role": "assistant", "tool_calls": msg.tool_calls})
                return await self.handle_tools(msg.tool_calls, depth + 1, recent)
            content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")

        return {"role": "assistant", "content": content}

    async def _finalize(self, stop_reason: str) -> dict:
        """End a turn that was cut short by the stuck-loop guard or the
        iteration cap. With synthesize_on_stop off (interactive), just report
        the stop. With it on (the workflow), make one more model call with no
        tools, asking it to write the answer from what it already gathered,
        and return that. This turns a runaway research turn into real output
        instead of an apology, because the gathered tool results are already
        in the message history."""
        if not self.synthesize_on_stop:
            self.messages.append({"role": "assistant", "content": stop_reason})
            return {"role": "assistant", "content": stop_reason}

        log.info("synthesizing final output from gathered context (no tools)")
        self.messages.append({
            "role": "user",
            "content": ("Stop using tools now. Using only the information you have "
                        "already gathered above, write the final output the task "
                        "asked for. Do not call any tools."),
        })
        resp = ollama.chat(
            model=MODEL_NAME,
            messages=self.build_messages_for_model(),
            options={"temperature": MODEL_TEMPERATURE},
            think=MODEL_THINKING,
        )
        msg = resp["message"]
        content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
        final = {"role": "assistant", "content": content or stop_reason}
        self.messages.append(final)
        return final

    async def run_turn(self) -> dict:
        """Run one user turn end to end: the initial model call, then the
        tool loop if the model asks for tools. Assumes the user message has
        already been appended to self.messages. Returns the final assistant
        message and appends it to history.

        This is exactly the body of Part 6's interactive loop, pulled out so
        the ICM workflow runner can drive a single turn the same way.
        """
        resp = ollama.chat(
            model=MODEL_NAME,
            messages=self.build_messages_for_model(),
            tools=self.ollama_tools,
            options={"temperature": MODEL_TEMPERATURE},
            think=MODEL_THINKING,
        )
        msg = resp["message"]

        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                log.debug("tool call: %s(%s)", tc.function.name, tc.function.arguments)
            self.messages.append({"role": "assistant", "tool_calls": msg.tool_calls})
            final = await self.handle_tools(msg.tool_calls)
            self.messages.append(final)
            return final

        final = {"role": "assistant", "content": msg.content}
        self.messages.append(final)
        return final


async def _main():
    agent = Agent()
    try:
        await agent.connect("search-server", "mcp-search-part3", [])
        await agent.connect("browser-server", "mcp-browser-stage5", [])
        agent.rebuild_ollama_tools()

        log.info("agent session %s; %d tools available across %d servers",
                 agent.session_id, len(agent.ollama_tools), len(agent.mcp_sessions))
        print(f"\n--- Agent session: {agent.session_id} ---")
        print("Type 'quit' to exit.\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in ("quit", "exit"):
                break

            agent.messages.append({"role": "user", "content": user_input})
            final = await agent.run_turn()
            print(f"Assistant: {final['content']}\n")
            agent.save_history()
    finally:
        # Clean up any persistent browser tabs this session opened.
        try:
            if "browser-server" in agent.mcp_sessions:
                await agent.mcp_sessions["browser-server"].call_tool("close_all_tabs", {})
        except Exception as e:  # noqa: BLE001
            log.debug("tab cleanup on shutdown failed: %s", e)
        await agent.close()


def chat():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(_main())


if __name__ == "__main__":
    chat()
