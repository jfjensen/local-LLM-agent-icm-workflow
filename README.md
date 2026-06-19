# Local LLM agent driven by an ICM workspace

Code for Part 7 of the *Build Your Own Claude Code* series. The agent from
Part 6 does not change. What changes is where its context comes from: a
folder of numbered stages, each carrying a plain-markdown contract that
tells the agent what to read, what to do, and what to write. A human
reviews each stage's output before the next stage runs.

This snapshot is the full thing (`stage5`, the last stage of the article).
It will be split into the earlier self-contained stage folders once it runs
clean. The planned layout is `stage1` (docker services), then `stage2`
(loader), `stage3` (driver and gates), `stage4` (outline handoff), and
`stage5` (draft, plus the `proposed/` hook).

## Prerequisites

Bring up the two local services first (see `stage1/README.md`):

```bash
cd stage1
docker compose up -d
```

That starts camofox-browser on port 9500 and SearXNG on port 8090, the
ports `config.toml` expects. You also need Ollama with a tool-capable
model (default `qwen3.5:9b`).

## Install

```bash
git clone https://github.com/jfjensen/local-LLM-agent-icm-workflow.git
cd local-LLM-agent-icm-workflow
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -e .
```

You also need Ollama with a tool-capable model (default `qwen3.5:9b`),
SearXNG, and camofox-browser running, the same stack as Part 6. Settings
live in `config.toml`.

## The deterministic probe (no model)

```bash
cd stage5
python ../probe_loader.py 01-scope
python ../probe_loader.py 03-outline   # shows missing inputs before earlier stages run
```

This prints the context the runner would assemble for a stage: the
resolved inputs by layer, the scoped tools, and a rough token count. It
calls no model and starts no servers, so it is the same every run.

## Running the pipeline

```bash
cd stage5
mcp-workflow-stage5            # run the next not-done stage, then stop at the review gate
mcp-workflow-stage5 --status   # show which stages are done
mcp-workflow-stage5 --stage 02-research   # force a re-run of one stage
mcp-workflow-stage5 --reset    # delete all produced output
mcp-workflow-stage5 --all      # run straight through without stopping
```

Edit the one-line idea in `stage5/workspace/pipeline/01-scope/input.md`
before the first run. After each stage, read and edit the file in that
stage's `output/` folder, then re-run to continue.

## Swapping workspaces

A workspace is just a folder, so the same agent runs a different course by
pointing at a different one. `stage5/workspace-rust/` is a second workspace
for a beginners' Rust course. It is a copy of the first that differs in only
two files: the audience profile (`_config/audience.md`) and the one-line
idea (`01-scope/input.md`). Every stage contract, the routing, the tool-use
reference, and the voice guide are byte-identical. That is the "configure
the factory, not the product" idea: the pipeline is the factory, the course
is what it produces.

Run the Rust workspace by pointing the runner at it:

```bash
cd stage5
mcp-workflow-stage5 --workspace workspace-rust
python ../probe_loader.py 01-scope --workspace workspace-rust
```

Or make it the default by setting `workflow.workspace_dir` in `config.toml`.

## References

- The agent and MCP servers come from Part 6:
  https://github.com/jfjensen/local-LLM-agent-mcp-interaction
- ICM: Van Clief and McDermott, *Interpretable Context Methodology*,
  arXiv:2603.16021.
