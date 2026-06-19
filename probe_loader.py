"""
probe_loader.py — inspect a stage's assembled context without a model.

This is the deterministic half of Part 7. It loads one stage exactly the
way the workflow runner does, then prints what would go to the model: the
resolved input files (by layer), the tools the stage scopes itself to, the
assembled system and working text, and a rough token count. No model is
called and no servers are started, so the output is the same every run.

Run it from the stage folder:
    cd stage5
    python ../probe_loader.py 01-scope

Or from the repo root, pointing at the workspace:
    python probe_loader.py 01-scope --workspace stage5/workspace

Add --full to print the whole assembled text instead of a preview.
"""

import argparse
from pathlib import Path

from mcp_agent_05.workflow import load_stage_context, est_tokens, tools_summary


def _default_workspace() -> str:
    for candidate in ("workspace", "stage5/workspace"):
        if Path(candidate).is_dir():
            return candidate
    return "workspace"


def _preview(text: str, full: bool, n: int = 1200) -> str:
    if full or len(text) <= n:
        return text
    return text[:n] + f"\n... [{len(text) - n} more chars; use --full to see all]"


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect a stage's assembled ICM context.")
    p.add_argument("stage", nargs="?", default="01-scope", help="stage name, e.g. 02-research")
    p.add_argument("--workspace", default=None, help="path to the workspace folder")
    p.add_argument("--full", action="store_true", help="print the full assembled text")
    args = p.parse_args()

    workspace = args.workspace or _default_workspace()
    ctx = load_stage_context(workspace, args.stage)

    print("=" * 70)
    print(f"workspace : {Path(workspace).resolve()}")
    print(f"stage     : {ctx.name}")
    print(f"tools     : {tools_summary(ctx.tool_allow)}")
    if ctx.for_each is not None:
        fe = ctx.for_each
        state = f"{len(fe.modules)} {fe.item}(s)" if fe.exists else "MISSING"
        print(f"for each  : {fe.item} in {fe.rel_path}  ->  {state}")
    print(f"outputs   : {', '.join(ctx.outputs) if ctx.outputs else '(none declared!)'}")
    print("-" * 70)

    print("resolved inputs:")
    if not ctx.inputs:
        print("  (none)")
    for r in ctx.inputs:
        state = f"{r.chars} chars" if r.exists else "MISSING"
        kind = "reference" if r.layer == 3 else "working"
        print(f"  L{r.layer} {kind:9} {r.rel_path}  ->  {state}")
    if ctx.missing:
        print(f"\n  NOTE: {len(ctx.missing)} required input(s) missing. This stage "
              f"cannot run until the earlier stage(s) produce them.")
    print("-" * 70)

    sys_tok, usr_tok = est_tokens(ctx.system_text), est_tokens(ctx.user_text)
    print("context window for this stage:")
    print(f"  system (L0 + L1 + L3 reference): {len(ctx.system_text):6} chars  ~{sys_tok} tokens")
    print(f"  working (L2 process + L4 input): {len(ctx.user_text):6} chars  ~{usr_tok} tokens")
    print(f"  total                          : "
          f"{len(ctx.system_text) + len(ctx.user_text):6} chars  ~{sys_tok + usr_tok} tokens")
    print("=" * 70)

    print("\n----- SYSTEM TEXT (identity + routing + reference) -----\n")
    print(_preview(ctx.system_text, args.full))
    print("\n----- WORKING TEXT (process + working material) -----\n")
    print(_preview(ctx.user_text, args.full))


if __name__ == "__main__":
    main()
