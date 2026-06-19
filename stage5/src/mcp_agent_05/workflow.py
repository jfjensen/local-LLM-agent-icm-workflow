"""
The ICM runtime (Part 7)
========================
This module is the whole of Part 7's new code. It does three things:

  1. Reads a stage's context from files (the layered loader). Given a
     stage folder, it reads the workspace identity (Layer 0), the
     workspace routing (Layer 1), and the stage contract (Layer 2),
     then resolves the contract's Inputs table to load only the
     reference (Layer 3) and working (Layer 4) files that stage needs.

  2. Runs one stage. It builds the Part 6 agent, sets its system prompt
     from the assembled context, connects only the MCP servers the
     stage's contract declares (tool scoping), feeds the contract's
     Process text as a single turn, and writes the result to the
     stage's output/ folder.

  3. Drives the pipeline. It walks the numbered stage folders in order,
     runs the first stage whose output/ is empty, and then stops at a
     review gate so a human can read and edit the output before the
     next stage runs.

The agent itself does not change. Only how its context is filed changes.

Importing this module does NOT import ollama or the MCP client, so the
deterministic probe (probe_loader.py) can load and inspect a stage's
context without a model or any servers running. The agent is imported
lazily, inside run_stage, only when a stage is actually executed.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from mcp_browser_config import WORKSPACE_DIR

# Layer 0 and Layer 1 file names, at the top of the workspace.
LAYER0_FILE = "CLAUDE.md"      # identity: which workspace, what is here
LAYER1_FILE = "CONTEXT.md"     # routing: the stages, the shared resources
PIPELINE_DIR = "pipeline"      # holds the numbered stage folders

# Maps the server names a contract may declare to the console script that
# starts that MCP server. Tool scoping connects only the listed servers.
SERVER_COMMANDS: dict[str, tuple[str, list[str]]] = {
    "search-server": ("mcp-search-part3", []),
    "browser-server": ("mcp-browser-stage5", []),
}

# A stage folder is one like 01-scope, 02-research, ... (NN-name). The
# proposed/ folder is deliberately not matched: it is a staging area for
# Part 8, not a stage the pipeline runs.
_STAGE_RE = re.compile(r"^\d\d-")


# --------------------------------------------------------------------------
# Parsing the stage contract (Layer 2)
# --------------------------------------------------------------------------

@dataclass
class InputRef:
    layer: int          # 3 (reference) or 4 (working)
    rel_path: str       # as written in the contract, relative to the stage dir
    resolved: Path      # absolute path on disk
    exists: bool
    text: str = ""      # file content, "" if missing
    chars: int = 0


@dataclass
class ForEach:
    item: str                       # the noun, e.g. "module"
    rel_path: str                   # the source file, as written in the contract
    resolved: Path
    exists: bool
    modules: list[tuple[str, str]]  # (heading, body) per item, original casing


@dataclass
class StageContext:
    name: str
    stage_dir: Path
    inputs: list[InputRef]
    tool_allow: dict[str, set[str] | None]   # server -> allowed tools, None = all
    process: str
    outputs: list[str]              # declared output file names
    system_text: str               # Layer 0 + Layer 1 + Layer 3 (reference)
    user_text: str                 # Layer 2 process + Layer 4 (working)
    for_each: ForEach | None = None  # if set, run the Process once per item
    missing: list[str] = field(default_factory=list)  # rel_paths that do not exist


def _split_sections(md: str) -> dict[str, str]:
    """Split a markdown file into a {heading: body} dict on '## ' headings.
    The heading key is lowercased and stripped (e.g. 'inputs', 'process')."""
    sections: dict[str, str] = {}
    current = None
    buf: list[str] = []
    for line in md.splitlines():
        if line.startswith("## "):
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = line[3:].strip().lower()
            buf = []
        else:
            if current is not None:
                buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return sections


def _parse_inputs(body: str, stage_dir: Path) -> list[InputRef]:
    """Parse the Inputs table. Each line looks like:
        - Layer 4 (working): ../01-scope/output/objectives.md
        - Layer 3 (reference): ../../_config/audience.md
    """
    refs: list[InputRef] = []
    line_re = re.compile(r"-\s*Layer\s*(\d)\s*\(([^)]*)\)\s*:\s*(.+?)\s*$", re.IGNORECASE)
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("-"):
            continue
        m = line_re.match(line)
        if not m:
            continue
        layer = int(m.group(1))
        rel = m.group(3).strip()
        resolved = (stage_dir / rel).resolve()
        exists = resolved.is_file()
        text = ""
        if exists:
            text = resolved.read_text(encoding="utf-8")
        refs.append(InputRef(
            layer=layer, rel_path=rel, resolved=resolved,
            exists=exists, text=text, chars=len(text),
        ))
    return refs


def _parse_tools(body: str) -> dict[str, set[str] | None]:
    """Parse the Tools section into {server: allowed tool names}, where a
    value of None means 'all tools on this server'. 'none' or empty means
    no servers at all. Two line shapes are accepted:

        search-server, browser-server          (all tools on each server)
        browser-server: summarize, extract     (only the named tools)

    Hyphens inside names are kept; only a leading bullet is stripped."""
    raw = body.strip()
    if not raw or raw.lower() == "none":
        return {}
    allow: dict[str, set[str] | None] = {}
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("- "):
            line = line[2:].strip()
        if not line or line.lower() == "none":
            continue
        if ":" in line:
            server, rest = line.split(":", 1)
            server = server.strip()
            tools = {t for t in re.split(r"[,\s]+", rest.strip()) if t}
            allow[server] = tools
        else:
            for server in re.split(r"[,\s]+", line):
                server = server.strip()
                if server:
                    allow.setdefault(server, None)
    return allow


def tools_summary(tool_allow: dict[str, set[str] | None]) -> str:
    """A human-readable one-line view of the scoped tools, for the probe
    and the run banner."""
    if not tool_allow:
        return "none"
    parts = []
    for server, allow in tool_allow.items():
        if allow is None:
            parts.append(f"{server} (all)")
        else:
            parts.append(f"{server}: {', '.join(sorted(allow))}")
    return "; ".join(parts)


def _parse_outputs(body: str) -> list[str]:
    """Parse the Outputs section. Each line is like:
        - objectives.md -> output/
    We only need the file name; the destination is always the stage's
    own output/ folder."""
    outs: list[str] = []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("-"):
            continue
        item = line[1:].strip()
        # Drop a "-> output/" suffix if present.
        item = item.split("->")[0].strip()
        if item:
            outs.append(item)
    return outs


def _split_modules(md: str) -> list[tuple[str, str]]:
    """Split a markdown document into (heading, body) pairs on top-level
    '## ' headings, preserving the original heading text. An H1 title line
    ('# ...') is ignored, so only the '## Module N: ...' sections become
    items. Used to iterate a stage over the modules of an outline."""
    mods: list[tuple[str, str]] = []
    heading = None
    buf: list[str] = []
    for line in md.splitlines():
        if line.startswith("## "):
            if heading is not None:
                mods.append((heading, "\n".join(buf).strip()))
            heading = line[3:].strip()
            buf = []
        else:
            if heading is not None:
                buf.append(line)
    if heading is not None:
        mods.append((heading, "\n".join(buf).strip()))
    return mods


def _parse_for_each(body: str, stage_dir: Path) -> ForEach | None:
    """Parse a 'For each' section of the shape '<item> in <relpath>', e.g.
    'module in ../03-outline/output/outline.md'. Returns None if absent."""
    body = body.strip()
    if not body:
        return None
    m = re.match(r"(\w+)\s+in\s+(.+)$", body, re.IGNORECASE)
    if not m:
        return None
    item = m.group(1)
    rel = m.group(2).strip()
    resolved = (stage_dir / rel).resolve()
    exists = resolved.is_file()
    modules = _split_modules(resolved.read_text(encoding="utf-8")) if exists else []
    return ForEach(item=item, rel_path=rel, resolved=resolved, exists=exists, modules=modules)


# --------------------------------------------------------------------------
# The layered loader
# --------------------------------------------------------------------------

def _read_if_exists(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def load_stage_context(workspace_dir: Path, stage_name: str) -> StageContext:
    """Assemble the context for one stage from files, following the ICM
    layer model. Returns a StageContext with the system text, the user
    text, the declared tools and outputs, and per-input detail (used by
    the probe). Does not call the model."""
    workspace_dir = Path(workspace_dir).resolve()
    stage_dir = workspace_dir / PIPELINE_DIR / stage_name
    contract_path = stage_dir / "CONTEXT.md"
    if not contract_path.is_file():
        raise FileNotFoundError(f"no stage contract at {contract_path}")

    layer0 = _read_if_exists(workspace_dir / LAYER0_FILE)
    layer1 = _read_if_exists(workspace_dir / LAYER1_FILE)

    sections = _split_sections(contract_path.read_text(encoding="utf-8"))
    inputs = _parse_inputs(sections.get("inputs", ""), stage_dir)
    tool_allow = _parse_tools(sections.get("tools", ""))
    process = sections.get("process", "").strip()
    outputs = _parse_outputs(sections.get("outputs", ""))
    for_each = _parse_for_each(sections.get("for each", ""), stage_dir)

    missing = [r.rel_path for r in inputs if not r.exists]
    if for_each is not None and not for_each.exists:
        missing.append(for_each.rel_path)

    # System text: identity + routing + the reference material (Layer 3).
    # Reference material is framed as constraints to follow.
    parts = []
    if layer0:
        parts.append(layer0.strip())
    if layer1:
        parts.append(layer1.strip())
    refs3 = [r for r in inputs if r.layer == 3 and r.exists]
    if refs3:
        block = ["# Reference material (follow these as constraints)"]
        for r in refs3:
            block.append(f"\n## {r.rel_path}\n\n{r.text.strip()}")
        parts.append("\n".join(block))
    system_text = "\n\n".join(parts).strip()

    # User text: the stage's process instruction + the working material
    # (Layer 4). Working material is framed as the input to transform.
    parts = []
    if process:
        parts.append(process)
    refs4 = [r for r in inputs if r.layer == 4 and r.exists]
    if refs4:
        block = ["# Working material (your input for this run)"]
        for r in refs4:
            block.append(f"\n## {r.rel_path}\n\n{r.text.strip()}")
        parts.append("\n".join(block))
    user_text = "\n\n".join(parts).strip()

    return StageContext(
        name=stage_name, stage_dir=stage_dir, inputs=inputs, tool_allow=tool_allow,
        process=process, outputs=outputs, system_text=system_text,
        user_text=user_text, for_each=for_each, missing=missing,
    )


def est_tokens(text: str) -> int:
    """A rough token estimate: about four characters per token. Good enough
    to show the per-stage window sizes the paper talks about."""
    return len(text) // 4


# --------------------------------------------------------------------------
# Stage listing and status (state lives on disk)
# --------------------------------------------------------------------------

def stage_dirs(workspace_dir: Path) -> list[Path]:
    pipeline = Path(workspace_dir).resolve() / PIPELINE_DIR
    if not pipeline.is_dir():
        return []
    return sorted(d for d in pipeline.iterdir() if d.is_dir() and _STAGE_RE.match(d.name))


def stage_is_done(stage_dir: Path) -> bool:
    """A stage is done when its output/ folder holds at least one real file.
    No separate state store: the filesystem is the state."""
    out = stage_dir / "output"
    if not out.is_dir():
        return False
    return any(f.is_file() and not f.name.startswith(".") for f in out.iterdir())


def clear_outputs(workspace_dir: Path) -> int:
    """Delete every produced output file (keeps hidden placeholders).
    Returns how many files were removed."""
    n = 0
    for sd in stage_dirs(workspace_dir):
        out = sd / "output"
        if not out.is_dir():
            continue
        for f in out.iterdir():
            if f.is_file() and not f.name.startswith("."):
                f.unlink()
                n += 1
    return n


def print_status(workspace_dir: Path) -> None:
    print(f"workspace: {Path(workspace_dir).resolve()}")
    for sd in stage_dirs(workspace_dir):
        mark = "done" if stage_is_done(sd) else "----"
        print(f"  [{mark}] {sd.name}")


# --------------------------------------------------------------------------
# Running a stage and driving the pipeline
# --------------------------------------------------------------------------

async def run_stage(workspace_dir: Path, stage_name: str) -> Path:
    """Run a single stage: load its context, connect only the tools it
    declares, run one turn, write the result to output/. Returns the path
    of the written output file."""
    # Lazy import so the loader/probe do not need ollama or the MCP client.
    from .main import Agent

    ctx = load_stage_context(workspace_dir, stage_name)
    if ctx.missing:
        raise FileNotFoundError(
            f"stage {stage_name} is missing required inputs: {', '.join(ctx.missing)}. "
            "Run the earlier stage(s) first, or check the Inputs table in its CONTEXT.md."
        )
    if not ctx.outputs:
        raise ValueError(f"stage {stage_name} declares no Outputs in its CONTEXT.md")

    unknown = [s for s in ctx.tool_allow if s not in SERVER_COMMANDS]
    if unknown:
        raise ValueError(f"stage {stage_name} declares unknown servers: {', '.join(unknown)}")

    agent = Agent()
    agent.system_text = ctx.system_text
    # In the workflow a stage must always write real output, even if the
    # model over-researches and trips the iteration cap. So end a cut-short
    # turn with a tool-free synthesis from what was gathered.
    agent.synthesize_on_stop = True
    try:
        for server in ctx.tool_allow:
            command, args = SERVER_COMMANDS[server]
            await agent.connect(server, command, args)
        if ctx.tool_allow:
            agent.rebuild_ollama_tools(allowed=ctx.tool_allow)

        print(f"\n=== running stage: {stage_name} ===")
        print(f"  tools: {tools_summary(ctx.tool_allow)}")
        if ctx.tool_allow:
            print(f"  exposed {len(agent.ollama_tools)} tool(s) to the model")
        print(f"  context: ~{est_tokens(ctx.system_text) + est_tokens(ctx.user_text)} tokens "
              f"(system ~{est_tokens(ctx.system_text)}, working ~{est_tokens(ctx.user_text)})")

        out_dir = ctx.stage_dir / "output"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / ctx.outputs[0]

        if ctx.for_each is not None:
            # Loop mode: run the Process once per item, with that item's text
            # added to the working material, and append the results. This
            # turns "write the whole course" into one bounded call per module,
            # which a small model completes far more reliably than one big
            # open-ended turn. Each call starts fresh (no prior module in
            # context), so the calls stay small and independent.
            fe = ctx.for_each
            print(f"  for each: {len(fe.modules)} {fe.item}(s) from {fe.rel_path}")
            pieces = []
            for i, (heading, body) in enumerate(fe.modules, 1):
                print(f"  [{i}/{len(fe.modules)}] {heading}")
                agent.messages = []
                item_block = (f"# The {fe.item} to write now\n\n"
                              f"## {heading}\n\n{body}")
                agent.messages.append({"role": "user", "content": ctx.user_text + "\n\n" + item_block})
                final = await agent.run_turn()
                pieces.append((final.get("content", "") or "").strip())
            content = "\n\n".join(p for p in pieces if p)
        else:
            agent.messages.append({"role": "user", "content": ctx.user_text})
            final = await agent.run_turn()
            content = final.get("content", "") or ""

        out_path.write_text(content, encoding="utf-8")
        print(f"  wrote: {out_path}  ({len(content)} chars)")
        return out_path
    finally:
        try:
            if "browser-server" in agent.mcp_sessions:
                await agent.mcp_sessions["browser-server"].call_tool("close_all_tabs", {})
        except Exception:  # noqa: BLE001
            pass
        await agent.close()


async def run_pipeline(workspace_dir: Path, run_all: bool = False) -> None:
    """Walk the stages in order. Run the first one whose output/ is empty,
    then stop at a review gate. With run_all=True, run straight through."""
    stages = stage_dirs(workspace_dir)
    if not stages:
        print("no stages found. Is the workspace path right?")
        return

    for sd in stages:
        if stage_is_done(sd):
            print(f"[skip] {sd.name}: output already present")
            continue

        await run_stage(workspace_dir, sd.name)

        if run_all:
            continue

        # The review gate. Stop here so the human can read and edit the
        # output before the next stage reads it.
        nxt = None
        idx = stages.index(sd)
        if idx + 1 < len(stages):
            nxt = stages[idx + 1].name
        print("\n--- review gate ---")
        print(f"Review and edit if needed:\n  {sd / 'output'}")
        if nxt:
            print(f"Then re-run this command to continue with: {nxt}")
        else:
            print("This was the last stage.")
        return

    print("\npipeline complete. Every stage has output.")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _resolve_workspace(arg: str | None) -> Path:
    return Path(arg) if arg else Path(WORKSPACE_DIR)


def main() -> None:
    import argparse
    import asyncio

    p = argparse.ArgumentParser(
        prog="mcp-workflow-stage5",
        description="Run the ICM course-research pipeline, one gated stage at a time.",
    )
    p.add_argument("--workspace", help="path to the ICM workspace (default from config.toml)")
    p.add_argument("--stage", help="run one named stage (e.g. 02-research), overwriting its output")
    p.add_argument("--all", action="store_true", help="run every remaining stage without stopping")
    p.add_argument("--reset", action="store_true", help="delete all produced output and exit")
    p.add_argument("--status", action="store_true", help="show which stages are done and exit")
    args = p.parse_args()

    workspace = _resolve_workspace(args.workspace)

    if args.reset:
        n = clear_outputs(workspace)
        print(f"cleared {n} output file(s).")
        return
    if args.status:
        print_status(workspace)
        return

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    if args.stage:
        asyncio.run(run_stage(workspace, args.stage))
    else:
        asyncio.run(run_pipeline(workspace, run_all=args.all))


if __name__ == "__main__":
    main()
