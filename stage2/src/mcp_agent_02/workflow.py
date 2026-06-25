"""
The ICM runtime (Part 7, stage 2): context from files
=====================================================
This is the first piece of Part 7. It does one thing: it reads a stage's
context from files and runs that one stage.

Given a stage folder, the loader reads the workspace identity (Layer 0),
the workspace routing (Layer 1), and the stage contract (Layer 2), then
resolves the contract's Inputs table to load only the reference (Layer 3)
and working (Layer 4) files that stage needs. It assembles those into a
system prompt and a user turn, builds the Part 6 agent, sets its system
prompt from the assembled context, runs one turn, and writes the result
to the stage's output/ folder.

There is no pipeline driver and no review gate yet (that is stage 3), and
no tool scoping yet (the scope stage uses no tools). This stage is just
the loader and a single run, so you can see the per-stage context come
together from plain files.

Importing this module does NOT import ollama or the MCP client, so the
deterministic probe (probe_loader.py) can load and inspect a stage's
context without a model running. The agent is imported lazily, inside
run_stage, only when a stage is actually executed.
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

# A stage folder is one like 01-scope, 02-research, ... (NN-name).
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
class StageContext:
    name: str
    stage_dir: Path
    inputs: list[InputRef]
    process: str
    outputs: list[str]              # declared output file names
    system_text: str               # Layer 0 + Layer 1 + Layer 3 (reference)
    user_text: str                 # Layer 2 process + Layer 4 (working)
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
        - Layer 4 (working): input.md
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
        item = item.split("->")[0].strip()
        if item:
            outs.append(item)
    return outs


# --------------------------------------------------------------------------
# The layered loader
# --------------------------------------------------------------------------

def _read_if_exists(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def load_stage_context(workspace_dir: Path, stage_name: str) -> StageContext:
    """Assemble the context for one stage from files, following the ICM
    layer model. Returns a StageContext with the system text, the user
    text, the declared outputs, and per-input detail (used by the probe).
    Does not call the model."""
    workspace_dir = Path(workspace_dir).resolve()
    stage_dir = workspace_dir / PIPELINE_DIR / stage_name
    contract_path = stage_dir / "CONTEXT.md"
    if not contract_path.is_file():
        raise FileNotFoundError(f"no stage contract at {contract_path}")

    layer0 = _read_if_exists(workspace_dir / LAYER0_FILE)
    layer1 = _read_if_exists(workspace_dir / LAYER1_FILE)

    sections = _split_sections(contract_path.read_text(encoding="utf-8"))
    inputs = _parse_inputs(sections.get("inputs", ""), stage_dir)
    process = sections.get("process", "").strip()
    outputs = _parse_outputs(sections.get("outputs", ""))

    missing = [r.rel_path for r in inputs if not r.exists]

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
        name=stage_name, stage_dir=stage_dir, inputs=inputs,
        process=process, outputs=outputs, system_text=system_text,
        user_text=user_text, missing=missing,
    )


def est_tokens(text: str) -> int:
    """A rough token estimate: about four characters per token. Good enough
    to show the per-stage window sizes the paper talks about."""
    return len(text) // 4


# --------------------------------------------------------------------------
# Stage listing (state lives on disk)
# --------------------------------------------------------------------------

def stage_dirs(workspace_dir: Path) -> list[Path]:
    pipeline = Path(workspace_dir).resolve() / PIPELINE_DIR
    if not pipeline.is_dir():
        return []
    return sorted(d for d in pipeline.iterdir() if d.is_dir() and _STAGE_RE.match(d.name))


# --------------------------------------------------------------------------
# Running a single stage
# --------------------------------------------------------------------------

async def run_stage(workspace_dir: Path, stage_name: str) -> Path:
    """Run a single stage: load its context, run one turn with the agent,
    write the result to output/. The scope stage uses no tools, so no MCP
    servers are connected here. Returns the path of the written file."""
    # Lazy import so the loader/probe do not need ollama or the MCP client.
    from .main import Agent

    ctx = load_stage_context(workspace_dir, stage_name)
    if ctx.missing:
        raise FileNotFoundError(
            f"stage {stage_name} is missing required inputs: {', '.join(ctx.missing)}. "
            "Check the Inputs table in its CONTEXT.md."
        )
    if not ctx.outputs:
        raise ValueError(f"stage {stage_name} declares no Outputs in its CONTEXT.md")

    agent = Agent()
    agent.system_text = ctx.system_text
    try:
        print(f"\n=== running stage: {stage_name} ===")
        print(f"  context: ~{est_tokens(ctx.system_text) + est_tokens(ctx.user_text)} tokens "
              f"(system ~{est_tokens(ctx.system_text)}, working ~{est_tokens(ctx.user_text)})")

        agent.messages.append({"role": "user", "content": ctx.user_text})
        final = await agent.run_turn()
        content = final.get("content", "") or ""

        out_dir = ctx.stage_dir / "output"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / ctx.outputs[0]
        out_path.write_text(content, encoding="utf-8")
        print(f"  wrote: {out_path}  ({len(content)} chars)")
        return out_path
    finally:
        await agent.close()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _resolve_workspace(arg: str | None) -> Path:
    return Path(arg) if arg else Path(WORKSPACE_DIR)


def main() -> None:
    import argparse
    import asyncio

    p = argparse.ArgumentParser(
        prog="mcp-workflow-stage2",
        description="Run one ICM stage, with its context loaded from files.",
    )
    p.add_argument("--workspace", help="path to the ICM workspace (default from config.toml)")
    p.add_argument("--stage", help="stage name to run (default: the first stage in the pipeline)")
    args = p.parse_args()

    workspace = _resolve_workspace(args.workspace)

    stage = args.stage
    if not stage:
        stages = stage_dirs(workspace)
        if not stages:
            print("no stages found. Is the workspace path right?")
            return
        stage = stages[0].name

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(run_stage(workspace, stage))


if __name__ == "__main__":
    main()
