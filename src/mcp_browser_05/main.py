"""
Stage 2: Browser MCP server (snippet, urls, structure, extract, summarize)
==========================================================================
Five reader tools over the camofox-browser accessibility snapshot. None
of them returns the raw snapshot to the agent; each returns a small,
purposeful slice, and the work of producing it happens inside the server.

  - fetch_snippet : the head of the page, for a quick look
  - fetch_urls    : the page's links as {text, url} pairs
  - fetch_structure: the page's heading outline
  - extract       : named fields as JSON, via chunk-and-merge over the
                    whole page (no truncation), with an array cleanup pass
  - summarize     : a prose summary, combining per-chunk summaries
                    (map-reduce by default, or refine)

Large pages are chunked rather than truncated, so content in the middle
of a page (a Wikipedia infobox, say) is read instead of dropped.

Prerequisites:
  - camofox-browser running locally (see ../stage1/)

Run with:
    mcp-browser-stage5

Probe with:
    python ../inspect_any.py mcp_browser_05.main
    python ../inspect_any.py mcp_browser_05.main fetch_snippet --kv url=https://example.com
"""

import json
import logging
import re
import uuid
import time
from typing import Literal
from urllib.parse import urljoin
import httpx
import ollama
from mcp.server.fastmcp import FastMCP

from mcp_browser_config import (
    CAMOFOX_URL,
    SETTLE_SECONDS,
    MODEL_NAME,
    MODEL_TEMPERATURE,
    CHUNK_CHARS,
    OVERLAP_LINES,
    SNIPPET_CHARS,
    MAX_LINK_LABEL_CHARS,
    SUMMARIZE_STRATEGY,
    ACTION_TOOL_STYLE,
    WAIT_TIMEOUT_MS,
    WAIT_FOR_NETWORK,
    ACTION_RESULT_SNIPPET,
    ACTION_SNIPPET_CHARS,
)

log = logging.getLogger(__name__)

mcp = FastMCP("browser-server")


def _open_tab(client: httpx.Client, user_id: str, url: str, session_key: str | None = None) -> str:
    # Use the canonical core POST /tabs endpoint, which takes
    # {userId, sessionKey, url} and returns {tabId, url}. The older
    # OpenClaw /tabs/open shim that earlier parts used now requires a
    # pre-established canonical profile (it answers "Use core POST /tabs
    # first"), so core /tabs is the route that actually creates a tab on
    # current camofox builds. sessionKey groups tabs for a user; defaulting
    # it to the user_id gives each user_id its own session, which is fine
    # for both the one-shot readers and the persistent action tabs.
    r = client.post(
        f"{CAMOFOX_URL}/tabs",
        json={"userId": user_id, "sessionKey": session_key or user_id, "url": url},
        timeout=60.0,
    )
    r.raise_for_status()
    body = r.json()
    tab_id = body.get("tabId") or body.get("id")
    if not tab_id:
        raise RuntimeError(f"camofox returned no tabId: {body}")
    return tab_id


def _get_snapshot(client: httpx.Client, user_id: str, tab_id: str) -> str:
    r = client.get(
        f"{CAMOFOX_URL}/tabs/{tab_id}/snapshot",
        params={"userId": user_id},
        timeout=30.0,
    )
    r.raise_for_status()
    ct = r.headers.get("content-type", "")
    if "application/json" in ct:
        data = r.json()
        return (
            data.get("snapshot")
            or data.get("aria")
            or data.get("text")
            or str(data)
        )
    return r.text


def _close_tab(client: httpx.Client, user_id: str, tab_id: str) -> None:
    try:
        client.delete(
            f"{CAMOFOX_URL}/tabs/{tab_id}",
            params={"userId": user_id},
            timeout=10.0,
        )
    except Exception:
        pass


def _snippet(snapshot: str) -> str:
    """Return the head of the snapshot, up to SNIPPET_CHARS. If the page
    was longer, append a marker telling the model the slice is partial
    and which tools to use for the rest."""
    if len(snapshot) <= SNIPPET_CHARS:
        return snapshot
    head = snapshot[:SNIPPET_CHARS]
    marker = (
        "\n\n...[snippet ends here. This is only the top of the page. "
        "Use `summarize` for the full content, or `extract` for specific "
        "named fields.]"
    )
    return head + marker


# A link in the snapshot is a label line followed by an indented /url line:
#     - link "West Flanders" [e67]:
#       - /url: /wiki/West_Flanders
# The label is the quoted string; a label-less link looks like `- link [e40]:`.
_LINK_RE = re.compile(r'-\s+link\s+"(?P<label>.*)"\s+\[e\d+\]:\s*$')
_URL_RE = re.compile(r'-\s+/url:\s*(?P<url>.+?)\s*$')


def _parse_links(snapshot: str, base_url: str) -> list[dict]:
    """Extract {text, url} pairs from a snapshot.

    Rules (confirmed against real camofox output):
      - pair each `- link "label" [eN]:` with the following `- /url:` line
      - strip surrounding quotes from the URL
      - drop links whose URL is a pure fragment ("#...")
      - drop label-less links
      - resolve relative and protocol-relative URLs to absolute
      - dedupe by resolved URL, keeping the first label seen
      - cap label length at MAX_LINK_LABEL_CHARS
    """
    lines = snapshot.splitlines()
    out: list[dict] = []
    seen: set[str] = set()

    for i, line in enumerate(lines):
        m = _LINK_RE.search(line)
        if not m:
            continue
        label = m.group("label").strip()
        if not label:
            continue  # drop label-less links

        # The /url line is normally the next non-empty line.
        url_raw = None
        for j in range(i + 1, min(i + 3, len(lines))):
            um = _URL_RE.search(lines[j])
            if um:
                url_raw = um.group("url").strip()
                break
        if not url_raw:
            continue

        # Strip surrounding quotes.
        if len(url_raw) >= 2 and url_raw[0] == '"' and url_raw[-1] == '"':
            url_raw = url_raw[1:-1]

        if not url_raw or url_raw.startswith("#"):
            continue  # drop pure fragments

        absolute = urljoin(base_url, url_raw)
        if absolute in seen:
            continue
        seen.add(absolute)

        if len(label) > MAX_LINK_LABEL_CHARS:
            label = label[: MAX_LINK_LABEL_CHARS - 1].rstrip() + "\u2026"

        out.append({"text": label, "url": absolute})

    return out


# A heading line carries a level but (per camofox) no element ref:
#     - heading "References" [level=2]
_HEADING_RE = re.compile(r'-\s+heading\s+"(?P<text>.*)"\s+\[level=(?P<level>\d+)\]')

# Heading texts that are page chrome, not article sections. Wikipedia and
# many other sites render a navigation/table-of-contents heading that is
# not part of the document outline.
_CHROME_HEADINGS = {"contents", "navigation menu", "navigation", "menu"}


def _parse_headings(snapshot: str) -> list[dict]:
    """Extract the heading outline as {level, text} entries, in order,
    skipping chrome headings like 'Contents' that are navigation, not
    article structure."""
    out: list[dict] = []
    for line in snapshot.splitlines():
        m = _HEADING_RE.search(line)
        if m:
            text = m.group("text").strip()
            if text.lower() in _CHROME_HEADINGS:
                continue
            out.append({"level": int(m.group("level")), "text": text})
    return out


def _chunk_by_lines(snapshot: str, chunk_chars: int, overlap_lines: int) -> list[str]:
    """Split a snapshot into overlapping chunks on line boundaries.

    The snapshot is line-oriented (each element is its own line), so we
    pack whole lines into a chunk until adding the next would exceed
    chunk_chars, then start a new chunk that repeats the last
    overlap_lines lines of the previous one. The overlap means a fact
    sitting on a chunk boundary is seen whole by at least one chunk,
    instead of being cut in half and missed by both.
    """
    lines = snapshot.splitlines()
    if not lines:
        return []

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    i = 0
    while i < len(lines):
        line = lines[i]
        add_len = len(line) + 1  # +1 for the rejoined newline

        # A single line bigger than the whole budget gets its own chunk;
        # splitting inside a line would break an accessibility element.
        if add_len > chunk_chars and not cur:
            chunks.append(line)
            i += 1
            continue

        if cur_len + add_len > chunk_chars and cur:
            chunks.append("\n".join(cur))
            if overlap_lines > 0:
                cur = cur[-overlap_lines:]
                cur_len = sum(len(x) + 1 for x in cur)
            else:
                cur = []
                cur_len = 0
            continue  # re-test the same line against the fresh chunk

        cur.append(line)
        cur_len += add_len
        i += 1

    if cur:
        chunks.append("\n".join(cur))

    return chunks


def _merge_extractions(schema: dict, partials: list[dict]) -> dict:
    """Combine per-chunk extraction results into one object.

    Scalar fields take the first non-null value found across chunks.
    Array fields are concatenated across chunks, in order, de-duplicated.

    Note: array merging is a UNION across chunks, so it tends to
    OVER-collect: a chunk that mentions a loosely-related item adds it to
    the list. The caller runs `_clean_array_field` afterwards to prune
    the union back to genuine matches.
    """
    props = schema.get("properties", {})
    out: dict = {}
    for field, spec in props.items():
        if spec.get("type") == "array":
            seen = set()
            merged: list = []
            for p in partials:
                val = p.get(field)
                if isinstance(val, list):
                    for item in val:
                        key = item if isinstance(item, (str, int, float, bool)) else str(item)
                        if key not in seen:
                            seen.add(key)
                            merged.append(item)
            out[field] = merged
        else:
            value = None
            for p in partials:
                val = p.get(field)
                if val not in (None, "", "null"):
                    value = val
                    break
            out[field] = value
    return out


def _clean_array_field(field: str, description: str, candidates: list) -> list:
    """Prune a merged array down to the items that genuinely match the
    field. The union from `_merge_extractions` over-collects across
    chunks (e.g. a 'major versions of Llama' field picking up Alpaca and
    Meditron, which are derived models, not versions). One LLM call with
    the field description filters the candidates back to real matches.

    Order and exact strings are preserved; the model only removes items.
    On any failure the original candidates are returned unchanged.
    """
    if len(candidates) <= 1:
        return candidates
    prompt = (
        "You are cleaning a list of candidate values that were collected "
        "for one field of a data-extraction result. Some candidates were "
        "picked up by mistake and do not actually belong. Keep only the "
        "candidates that genuinely match the field, using its description. "
        "Do not add anything. Do not reword kept items; return them "
        "exactly as given. Respond with ONLY a JSON array of the kept "
        "strings.\n\n"
        f"FIELD: {field}\n"
        f"DESCRIPTION: {description}\n"
        f"CANDIDATES: {json.dumps(candidates, ensure_ascii=False)}"
    )
    try:
        resp = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": MODEL_TEMPERATURE},
            format="json",
            think=False,
        )
        cleaned = json.loads(resp["message"]["content"])
        # The model may return {"items": [...]} or a bare [...]; handle both.
        if isinstance(cleaned, dict):
            for v in cleaned.values():
                if isinstance(v, list):
                    cleaned = v
                    break
        if isinstance(cleaned, list) and cleaned:
            # Only keep items that were actually in the candidate set, so
            # the model cannot invent new ones.
            allowed = set(map(str, candidates))
            kept = [c for c in cleaned if str(c) in allowed]
            return kept or candidates
        return candidates
    except (json.JSONDecodeError, Exception) as e:  # noqa: BLE001
        log.warning("array cleanup failed for %r: %s", field, e)
        return candidates


def _extract_from_chunk(schema: dict, chunk: str, url: str) -> dict:
    """Run the extraction model over a single chunk. Returns a dict
    (possibly with many null fields). On any failure returns {} so the
    caller can keep going with the other chunks."""
    prompt = (
        "You are a precise data extraction tool. Read the page snapshot "
        "below and return a JSON object that matches the schema. Use the "
        "property descriptions to find the right values. If a field is "
        "not present in THIS snapshot, set it to null. Do not invent "
        "values. Do not explain. Respond with ONLY the JSON object.\n\n"
        f"SCHEMA:\n{json.dumps(schema, indent=2)}\n\n"
        f"PAGE SNAPSHOT (from {url}):\n{chunk}"
    )
    try:
        resp = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": MODEL_TEMPERATURE},
            format="json",
            think=False,
        )
        return json.loads(resp["message"]["content"])
    except (json.JSONDecodeError, Exception) as e:  # noqa: BLE001
        log.warning("chunk extraction failed: %s", e)
        return {}


def _open_settle_snapshot(url: str, user_id: str) -> str:
    """Open a tab, wait, snapshot, close. Shared by extract and summarize.
    Returns the raw (untruncated) snapshot, or raises on failure."""
    one_shot = not user_id
    if one_shot:
        user_id = f"oneshot-{uuid.uuid4().hex[:8]}"
    with httpx.Client() as client:
        tab_id = _open_tab(client, user_id, url)
        time.sleep(SETTLE_SECONDS)
        try:
            snapshot = _get_snapshot(client, user_id, tab_id)
        finally:
            if one_shot:
                _close_tab(client, user_id, tab_id)
    return snapshot


@mcp.tool()
def fetch_snippet(url: str, user_id: str = "") -> str:
    """
    Fetch a webpage and return a short snippet from the top of it.

    This is the quick-look tool. It returns the head of the page's
    accessibility-tree snapshot, which is usually enough to tell what
    the page is and whether it is the right one. If the page is longer
    than the snippet, the result ends with a marker telling you to use
    `summarize` for the full content or `extract` for specific fields.

    Use this when you want a fast look at a page, or to confirm a URL is
    what you expect before doing more with it. For a full understanding
    of a long page, prefer `summarize`; for named fields, prefer
    `extract`.

    Args:
        url: The full URL to fetch (must include http:// or https://).
        user_id: Optional. If set, camofox reuses a browser context
            across calls (faster). Default opens a one-shot tab.

    Returns:
        The head of the page snapshot, with a marker if it was longer.
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://; got {url!r}"

    log.info("fetch_snippet %s", url)
    try:
        snapshot = _open_settle_snapshot(url, user_id)
    except Exception as e:
        log.warning("fetch_snippet failed: %s", e)
        return f"Error fetching snapshot: {e}"

    log.debug("snapshot is %d chars; snippet budget %d", len(snapshot), SNIPPET_CHARS)
    return _snippet(snapshot)


@mcp.tool()
def fetch_urls(url: str, user_id: str = "") -> str:
    """
    Fetch a webpage and return the links on it as a list of
    {text, url} pairs, where text is the link's visible label and url is
    the absolute target.

    Use this when you need to navigate from a page: to find which link to
    follow next, or to see what a page links out to. The list is
    deduplicated and the URLs are made absolute, so you can pass any of
    them straight to another tool.

    Args:
        url: The full URL to read links from.
        user_id: Optional, same semantics as for `fetch_snippet`.

    Returns:
        A JSON array of {"text": ..., "url": ...} objects.
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://; got {url!r}"

    log.info("fetch_urls %s", url)
    try:
        snapshot = _open_settle_snapshot(url, user_id)
    except Exception as e:
        log.warning("fetch_urls failed: %s", e)
        return f"Error fetching snapshot: {e}"

    links = _parse_links(snapshot, url)
    log.debug("found %d links on %s", len(links), url)
    if not links:
        return "No links found on the page."
    return json.dumps(links, indent=2, ensure_ascii=False)


@mcp.tool()
def fetch_structure(url: str, user_id: str = "") -> str:
    """
    Fetch a webpage and return its heading outline: the page's headings
    with their levels, in order, like a table of contents.

    Use this to see how a page is organized and whether the section you
    want is on it, before deciding what to read in full. Note that some
    pages (short stubs, pages whose content sits in tables or infoboxes
    rather than under headings) have a thin outline; in that case prefer
    `summarize` or `extract`.

    Args:
        url: The full URL to outline.
        user_id: Optional, same semantics as for `fetch_snippet`.

    Returns:
        A plain-text outline, one heading per line, indented by level.
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://; got {url!r}"

    log.info("fetch_structure %s", url)
    try:
        snapshot = _open_settle_snapshot(url, user_id)
    except Exception as e:
        log.warning("fetch_structure failed: %s", e)
        return f"Error fetching snapshot: {e}"

    headings = _parse_headings(snapshot)
    log.debug("found %d headings on %s", len(headings), url)
    if not headings:
        return "No headings found on the page."

    lines = []
    for h in headings:
        indent = "  " * (h["level"] - 1)
        lines.append(f"{indent}h{h['level']} {h['text']}")
    return "\n".join(lines)


def _extract_snapshot(snapshot: str, schema: dict | str, url: str) -> str:
    """Run schema extraction over a snapshot string: chunk it (no truncation),
    extract each chunk, merge, then clean array fields. Shared by the URL-first
    `extract` and the tab-aware `extract_tab`; `url` is used only for log lines
    and as context in the per-chunk prompt."""
    # A small model often serializes a nested JSON Schema as a STRING rather
    # than a JSON object, so accept either and parse a string here. (The tool
    # signatures take dict|str so MCP argument validation lets the string
    # through to us instead of rejecting it first.)
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except json.JSONDecodeError as e:
            return f"Error: schema is not valid JSON ({e}). Pass a JSON object describing the fields."
    if not isinstance(schema, dict):
        return f"Error: schema must be a JSON object, got {type(schema).__name__}."

    # Chunk the snapshot instead of truncating it. A page smaller than one
    # chunk is processed in a single pass; a larger page is split into
    # overlapping chunks, each extracted, then merged. This is what lets us
    # pull a field out of the middle of a long page (a Wikipedia infobox, say)
    # instead of dropping the middle on the floor.
    chunks = _chunk_by_lines(snapshot, CHUNK_CHARS, OVERLAP_LINES)
    log.info("extracting from %s: %d chars -> %d chunk(s), %d schema properties",
             url, len(snapshot), len(chunks), len(schema.get("properties", {})))

    partials: list[dict] = []
    for idx, chunk in enumerate(chunks):
        log.debug("extracting chunk %d/%d (%d chars)", idx + 1, len(chunks), len(chunk))
        partials.append(_extract_from_chunk(schema, chunk, url))

    if not partials:
        return "Extraction failed: no chunks could be processed."

    merged = _merge_extractions(schema, partials)

    # If chunking happened, array fields are a union across chunks and may
    # have over-collected. Run a cleanup pass per array field to prune the
    # union back to genuine matches. Skipped when there was only one chunk
    # (no union to clean) so single-page extracts pay nothing extra.
    if len(chunks) > 1:
        props = schema.get("properties", {})
        for field, spec in props.items():
            if spec.get("type") == "array" and isinstance(merged.get(field), list):
                before = merged[field]
                merged[field] = _clean_array_field(
                    field, spec.get("description", ""), before
                )
                if merged[field] != before:
                    log.debug("cleaned array %r: %d -> %d items",
                              field, len(before), len(merged[field]))

    return json.dumps(merged, indent=2)


@mcp.tool()
def extract(url: str, schema: dict | str, user_id: str = "") -> str:
    """
    Fetch a webpage and extract structured data from it according to a
    JSON Schema. The MCP server fetches the page, then asks a local
    Ollama model to populate the schema from the page contents. So the
    caller gets clean JSON back, without having to read or parse the
    snapshot itself.

    Use this tool when the user asks for specific fields that you can
    name in advance, especially on pages with structured content (WHOIS
    lookups, product pages, GitHub repos, recipes, tables of data).
    Arrays and nested objects are supported, since the work is done by
    an LLM and not by a constrained server-side extractor.

    Prefer `fetch` when the user asks an open-ended question or wants a
    free-form summary.

    Args:
        url: The full URL to extract from.
        schema: A JSON Schema describing the fields to extract. Property
            descriptions guide the extraction model in finding the right
            page content. Example:
                {
                    "type": "object",
                    "properties": {
                        "registrar": {"type": "string",
                                      "description": "Domain registrar name"},
                        "expiration_date": {"type": "string",
                                            "description": "Registrar Registration Expiration Date"},
                        "nameservers": {"type": "array",
                                        "items": {"type": "string"},
                                        "description": "Name Server entries"}
                    }
                }
        user_id: Optional, same semantics as for `fetch`.

    Returns:
        A JSON string with the extracted fields. If a field cannot be
        found, it is set to null.
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://; got {url!r}"

    try:
        snapshot = _open_settle_snapshot(url, user_id)
    except Exception as e:
        log.warning("fetch for extract failed: %s", e)
        return f"Error fetching snapshot: {e}"

    return _extract_snapshot(snapshot, schema, url)


def _summarize_chunk(chunk: str, question: str) -> str:
    """Summarize a single chunk, optionally focused by a question."""
    focus = (
        f"Focus on anything relevant to this question: {question}\n\n"
        if question else ""
    )
    prompt = (
        "Summarize the following page content concisely and factually. "
        "Keep concrete facts, names, numbers and dates. Do not add "
        "information that is not present. Ignore site navigation, search "
        "boxes, donation or fundraising banners, cookie notices, login "
        "prompts, and other page chrome; summarize only the article "
        "content itself. Do not preface with 'This page'.\n\n"
        f"{focus}PAGE CONTENT:\n{chunk}"
    )
    resp = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": MODEL_TEMPERATURE},
        think=False,
    )
    return resp["message"]["content"].strip()


def _refine_summary(running: str, chunk: str, question: str) -> str:
    """Refine an existing running summary with the content of a new chunk.
    This is the stateful strategy: the running summary IS the memory of
    what has been read so far."""
    focus = (
        f"Keep the summary focused on this question: {question}\n\n"
        if question else ""
    )
    prompt = (
        "You are refining a running summary of a long page as you read it "
        "in pieces. Below is the summary so far, then the next piece of "
        "the page. Produce an updated summary that folds in any new facts "
        "from the next piece. Keep it concise and factual. Ignore site "
        "navigation, donation or fundraising banners, cookie notices, and "
        "other page chrome; summarize only the article content. Do not "
        "drop important facts that were already in the summary. Do not "
        "invent anything.\n\n"
        f"{focus}SUMMARY SO FAR:\n{running}\n\n"
        f"NEXT PIECE OF THE PAGE:\n{chunk}"
    )
    resp = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": MODEL_TEMPERATURE},
        think=False,
    )
    return resp["message"]["content"].strip()


def _reduce_summaries(partials: list[str], question: str) -> str:
    """Combine independent per-chunk summaries into one (the reduce step
    of map-reduce). This is a DEDICATED prompt, not the per-chunk
    summarizer reused: because it sees all partials at once, it is the
    right place to discard the ones that only describe page chrome (a
    navigation block, a fundraising banner, a footer of category links),
    which is what keeps one junk chunk from polluting the final result."""
    focus = (
        f"Keep the summary focused on this question: {question}\n\n"
        if question else ""
    )
    joined = "\n\n".join(f"[Part {i + 1}]\n{s}" for i, s in enumerate(partials))
    prompt = (
        "Below are partial summaries of consecutive pieces of one web "
        "page. Combine them into a single concise, factual summary of the "
        "whole page. Some partials may only describe page chrome (site "
        "navigation, fundraising or donation banners, cookie notices, "
        "lists of category links, footers); discard those entirely and "
        "summarize only the actual article content. Keep concrete facts, "
        "names, numbers and dates. Do not invent anything. Do not refer to "
        "'parts' or 'summaries' in your answer; write about the page.\n\n"
        f"{focus}PARTIAL SUMMARIES:\n{joined}"
    )
    resp = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": MODEL_TEMPERATURE},
        think=False,
    )
    return resp["message"]["content"].strip()


def _summarize_snapshot(snapshot: str, question: str, url: str = "") -> str:
    """Summarize a snapshot string: chunk it (no truncation) and combine the
    per-chunk work (map-reduce or refine, per config). Shared by the URL-first
    `summarize` and the tab-aware `summarize_tab`; `url` is used only for the
    log line."""
    chunks = _chunk_by_lines(snapshot, CHUNK_CHARS, OVERLAP_LINES)
    log.info("summarizing %s: %d chars -> %d chunk(s)",
             url or "(tab)", len(snapshot), len(chunks))

    if not chunks:
        return "Nothing to summarize: the page snapshot was empty."

    # A single chunk needs no combining.
    if len(chunks) == 1:
        return _summarize_chunk(chunks[0], question)

    if SUMMARIZE_STRATEGY == "refine":
        # Refine: summarize the first chunk, then carry a running summary
        # forward, folding each subsequent chunk into it. More coherent,
        # but sequential.
        #
        # Guard against a known failure: a weak model sometimes responds
        # to a low-content chunk (a page's footer of category links, say)
        # by DESCRIBING that chunk and discarding the running summary it
        # was given. So if a refine step returns dramatically less than it
        # started with, we treat the chunk as adding nothing and keep the
        # prior summary instead of letting the tail of the page erase it.
        running = _summarize_chunk(chunks[0], question)
        for idx, chunk in enumerate(chunks[1:], start=2):
            log.debug("refining summary with chunk %d/%d", idx, len(chunks))
            refined = _refine_summary(running, chunk, question)
            if len(refined) < 0.5 * len(running):
                log.debug("refine step %d shrank summary %d -> %d; keeping prior",
                          idx, len(running), len(refined))
                continue
            running = refined
        return running

    # Default: map-reduce. Summarize each chunk independently (map), then
    # combine with a dedicated reduce step that discards chrome partials.
    # No single chunk is the final word, so a junk chunk cannot erase the
    # result, and the map phase does not depend on order.
    partials: list[str] = []
    for idx, chunk in enumerate(chunks):
        log.debug("map-summarizing chunk %d/%d", idx + 1, len(chunks))
        partials.append(_summarize_chunk(chunk, question))
    log.debug("reducing %d partial summaries", len(partials))
    return _reduce_summaries(partials, question)


@mcp.tool()
def summarize(url: str, question: str = "", user_id: str = "") -> str:
    """
    Fetch a webpage and return a concise summary of it. The MCP server
    fetches the page, and if it is large, splits it into overlapping
    chunks and combines per-chunk work into one summary (the strategy,
    map-reduce or refine, is set in config), so the whole page is
    summarized rather than a truncated slice.

    Use this tool when the user wants a free-form summary of a page, or
    an answer to an open question about a long page, rather than a fixed
    set of named fields (use `extract` for named fields).

    Args:
        url: The full URL to summarize.
        question: Optional. If set, the summary is focused on answering
            this question rather than being a general overview.
        user_id: Optional, same semantics as for `fetch`.

    Returns:
        A plain-text summary of the page.
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://; got {url!r}"

    try:
        snapshot = _open_settle_snapshot(url, user_id)
    except Exception as e:
        log.warning("fetch for summarize failed: %s", e)
        return f"Error fetching snapshot: {e}"

    return _summarize_snapshot(snapshot, question, url)


# ===========================================================================
# Part 6: interaction (persistent tabs + actions)
# ===========================================================================
#
# Everything above is URL-first: each reader opens a fresh tab, snapshots it,
# and closes it, so the agent never holds a tab. Interaction needs the
# opposite. A click or a keystroke only means something if the tab stays
# open across calls and the agent can name the tab it is acting on. So Part 6
# adds three things:
#
#   1. A persistent-tab lifecycle: open_tab -> (read/act, repeat) -> close_tab.
#      camofox keeps a tab alive until we DELETE it, so "persistent" just
#      means we hand the agent the tabId and stop auto-closing.
#   2. Action tools (click / type / press) keyed by that tabId and by an
#      element ref from the tab's latest snapshot.
#   3. A tab-aware reader, read_tab, so the agent can look at the CURRENT tab
#      after an action, rather than re-opening a URL (which would be a
#      different tab and lose all the interaction state).
#
# All persistent-tab calls share one camofox userId, so the agent only ever
# has to carry the tab_id. The Python server stays a thin forwarder: the tab
# state lives inside camofox, not here.
_ACT_USER = "agent-act"


def _snapshot_payload(client: httpx.Client, tab_id: str) -> dict:
    """Snapshot an open tab and return camofox's full JSON payload, which
    carries {url, snapshot, refsCount}. Unlike _get_snapshot (which returns
    only the snapshot text for the URL-first readers), this keeps the url and
    refsCount, which the action tools use to report what changed."""
    r = client.get(
        f"{CAMOFOX_URL}/tabs/{tab_id}/snapshot",
        params={"userId": _ACT_USER},
        timeout=30.0,
    )
    r.raise_for_status()
    data = r.json() if "application/json" in r.headers.get("content-type", "") else {}
    snapshot = (
        data.get("snapshot") or data.get("aria") or data.get("text") or ""
    )
    return {
        "url": data.get("url", ""),
        "snapshot": snapshot,
        "refsCount": data.get("refsCount"),
    }


def _wait_settled(client: httpx.Client, tab_id: str) -> None:
    """Ask camofox to wait for the page to settle after an action. camofox's
    /wait does domcontentloaded -> networkidle -> a hydration poll, which is
    the real fix for 'has the page finished reacting to my click yet'. This
    is best-effort: if the route is missing or times out we fall back to the
    fixed settle the URL-first readers use, so an older camofox build still
    works."""
    try:
        client.post(
            f"{CAMOFOX_URL}/tabs/{tab_id}/wait",
            json={
                "userId": _ACT_USER,
                "timeout": WAIT_TIMEOUT_MS,
                "waitForNetwork": WAIT_FOR_NETWORK,
            },
            timeout=(WAIT_TIMEOUT_MS / 1000.0) + 5.0,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("/wait unavailable or errored (%s); falling back to sleep", e)
        time.sleep(SETTLE_SECONDS)


def _do_action(kind: str, tab_id: str, ref: str, text: str, key: str, submit: bool, value: str = "") -> str:
    """The single code path behind every action tool, in both tool styles.

    Dispatches one camofox interaction, waits for the page to settle, then
    snapshots the tab to report the resulting url and a fresh ref count. The
    returned JSON deliberately reminds the model that refs have renumbered,
    because reusing a ref across actions is the failure mode that bites a
    small model hardest.

    On a camofox error (most importantly a stale or unknown ref) the error
    text is surfaced verbatim, since it already tells the agent to snapshot
    again, which is exactly what we want it to do."""
    with httpx.Client() as client:
        try:
            if kind == "click":
                if not ref:
                    return "Error: click needs a ref (an [eN] marker from the tab's latest read_tab)."
                client.post(
                    f"{CAMOFOX_URL}/tabs/{tab_id}/click",
                    json={"userId": _ACT_USER, "ref": ref},
                    timeout=30.0,
                ).raise_for_status()

            elif kind == "type":
                if not ref:
                    return "Error: type needs a ref for the field to type into."
                client.post(
                    f"{CAMOFOX_URL}/tabs/{tab_id}/type",
                    json={"userId": _ACT_USER, "ref": ref, "text": text},
                    timeout=60.0,
                ).raise_for_status()
                # There is no submit endpoint in camofox. Submitting a form is
                # either clicking its submit button or pressing Enter in the
                # field. submit=True takes the Enter path, which covers the
                # common search-box case in one call.
                if submit:
                    client.post(
                        f"{CAMOFOX_URL}/tabs/{tab_id}/press",
                        json={"userId": _ACT_USER, "key": "Enter"},
                        timeout=30.0,
                    ).raise_for_status()

            elif kind == "press":
                if not key:
                    return "Error: press needs a key, e.g. 'Enter' or 'Tab'."
                client.post(
                    f"{CAMOFOX_URL}/tabs/{tab_id}/press",
                    json={"userId": _ACT_USER, "key": key},
                    timeout=30.0,
                ).raise_for_status()

            elif kind == "select":
                # Choosing an option in a native <select>. camofox has no
                # granular endpoint for this, only the /act dispatcher, which
                # needs the SELECT element's ref (or a CSS selector) plus the
                # option value/label. Note: if the build does not assign a ref
                # to the <select>/combobox in its snapshot, there is nothing to
                # target and this cannot work; the error is surfaced as-is.
                if not ref:
                    return ("Error: select needs the ref of the dropdown (the combobox/select "
                            "element) from the latest read_tab. If the dropdown has no [eN] ref "
                            "in the snapshot, it cannot be selected on this build.")
                if not value:
                    return "Error: select needs a value (the option label or value to choose)."
                client.post(
                    f"{CAMOFOX_URL}/act",
                    json={"kind": "select", "targetId": tab_id, "userId": _ACT_USER,
                          "ref": ref, "value": value},
                    timeout=30.0,
                ).raise_for_status()

            else:
                return f"Error: unknown action {kind!r}. Use click, type, press, or select."

        except httpx.HTTPStatusError as e:
            # camofox returns a helpful body when an action fails on a changed
            # page. Observed shape: {"error": "Internal server error",
            # "hint": "The page may have changed. Call snapshot ...", "url": ...}.
            # The actionable message is in `hint`, not `error`, so prefer it;
            # this is what tells the agent to read_tab and retry.
            detail = ""
            try:
                body = e.response.json()
                detail = body.get("hint") or body.get("error", "")
            except Exception:  # noqa: BLE001
                detail = e.response.text[:300]
            log.info("action %s on tab %s failed: %s", kind, tab_id, detail)
            return (
                f"Error performing {kind}: {detail or e}. "
                "If this looks like a stale ref, call read_tab to get fresh "
                "refs and try again."
            )
        except Exception as e:  # noqa: BLE001
            log.warning("action %s on tab %s errored: %s", kind, tab_id, e)
            return f"Error performing {kind}: {e}"

        # The action landed. Let the page settle, then look at the result.
        _wait_settled(client, tab_id)
        try:
            payload = _snapshot_payload(client, tab_id)
        except Exception as e:  # noqa: BLE001
            return (
                f'{{"ok": true, "action": "{kind}", '
                f'"note": "Action done, but re-snapshot failed: {e}. Call read_tab."}}'
            )

    result: dict = {
        "ok": True,
        "action": kind,
        "ref": ref or None,
        "url": payload["url"],
        "refsCount": payload["refsCount"],
        "note": (
            "Element refs are renumbered after every action; call read_tab "
            "for fresh refs before your next action. To READ the resulting "
            "page, use read_tab / summarize_tab / extract_tab on this tab, "
            "NOT the page URL: a result page (such as a form POST target) may "
            "not be fetchable by URL."
        ),
    }
    # The deferred decision (see config [acting].action_result_snippet): does
    # carrying a head-snippet here help the small model see what changed
    # without a separate read_tab call? Off by default; the hook lives here so
    # we can flip it on during the multi-step demos and compare.
    if ACTION_RESULT_SNIPPET and payload["snapshot"]:
        result["snippet"] = payload["snapshot"][:ACTION_SNIPPET_CHARS]

    log.info("action %s on tab %s -> url=%s refs=%s",
             kind, tab_id, payload["url"], payload["refsCount"])
    return json.dumps(result, indent=2, ensure_ascii=False)


# --- Persistent-tab lifecycle tools (always registered) -------------------

def open_tab(url: str) -> str:
    """
    Open a webpage in a persistent browser tab and return a tab_id handle.

    Use this ONLY when you need to interact with the page (click a link or
    button, type into a field, submit a form). For plain reading, prefer the
    URL-first tools (fetch_snippet, summarize, extract, fetch_urls,
    fetch_structure), which do not need a tab handle.

    The tab stays open across calls so you can act on it. After opening,
    call read_tab(tab_id) to see the page and its interactive element refs.
    Close the tab with close_tab(tab_id) when you are finished.

    Args:
        url: The full URL to open (must include http:// or https://).

    Returns:
        JSON with the tab_id, the settled url, and the element ref count.
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://; got {url!r}"

    log.info("open_tab %s", url)
    try:
        with httpx.Client() as client:
            tab_id = _open_tab(client, _ACT_USER, url)
            _wait_settled(client, tab_id)
            payload = _snapshot_payload(client, tab_id)
    except Exception as e:  # noqa: BLE001
        log.warning("open_tab failed: %s", e)
        return f"Error opening tab: {e}"

    return json.dumps({
        "tab_id": tab_id,
        "url": payload["url"] or url,
        "refsCount": payload["refsCount"],
        "note": "Call read_tab(tab_id) to see the page and its [eN] element refs.",
    }, indent=2, ensure_ascii=False)


def read_tab(tab_id: str, mode: str = "snippet") -> str:
    """
    Read the CURRENT state of an open tab (one you opened with open_tab).

    Always read_tab right before an action, because the element refs you
    need (the [eN] markers) come from the latest snapshot and are renumbered
    after every action and navigation. A ref from an earlier read is stale.

    Args:
        tab_id: The handle returned by open_tab.
        mode: What to return:
            "snippet"   - the head of the page snapshot, including the [eN]
                          refs on interactive elements (the default; use this
                          to find the ref you want to click or type into).
            "urls"      - the page's links as {text, url} pairs.
            "structure" - the page's heading outline.

    Returns:
        The requested view of the current tab.
    """
    try:
        with httpx.Client() as client:
            payload = _snapshot_payload(client, tab_id)
    except Exception as e:  # noqa: BLE001
        log.warning("read_tab failed: %s", e)
        return (
            f"Error reading tab {tab_id}: {e}. The tab may have been closed; "
            "open_tab again if you still need it."
        )

    snapshot = payload["snapshot"]
    base_url = payload["url"]
    if mode == "urls":
        links = _parse_links(snapshot, base_url)
        return json.dumps(links, indent=2, ensure_ascii=False) if links else "No links found."
    if mode == "structure":
        headings = _parse_headings(snapshot)
        if not headings:
            return "No headings found on the page."
        return "\n".join("  " * (h["level"] - 1) + f"h{h['level']} {h['text']}" for h in headings)
    # default: snippet (keeps the [eN] refs visible for the next action)
    return _snippet(snapshot)


def close_tab(tab_id: str) -> str:
    """
    Close a persistent tab opened with open_tab. Call this when you have
    finished interacting with a page, to free the browser tab.

    Args:
        tab_id: The handle returned by open_tab.

    Returns:
        A short confirmation.
    """
    with httpx.Client() as client:
        _close_tab(client, _ACT_USER, tab_id)
    log.info("close_tab %s", tab_id)
    return f"Closed tab {tab_id}."


def _close_all_act_tabs() -> None:
    """Tear down the whole persistent browsing session for the action user,
    closing every tab it holds. camofox exposes DELETE /sessions/:userId for
    this. Best-effort: cleanup failures are logged, not raised."""
    try:
        with httpx.Client() as client:
            client.delete(f"{CAMOFOX_URL}/sessions/{_ACT_USER}", timeout=10.0)
        log.info("closed all tabs for %s", _ACT_USER)
    except Exception as e:  # noqa: BLE001
        log.debug("close_all_tabs cleanup failed: %s", e)


def close_all_tabs() -> str:
    """
    Close ALL persistent browser tabs at once (tears down the browsing
    session). You normally do not need this; the agent calls it automatically
    on shutdown so tabs do not leak between sessions. Opening a tab afterwards
    starts a fresh session.

    Returns:
        A short confirmation.
    """
    _close_all_act_tabs()
    return "Closed all browser tabs."


def summarize_tab(tab_id: str, question: str = "") -> str:
    """
    Summarize the CURRENT page in an open tab, using the same whole-page
    chunk-and-combine summarizer as `summarize`, but reading the live tab
    instead of opening a URL. Use this after you have navigated or interacted
    your way to a page and want a full summary of it (read_tab only returns
    the head of the page; this reads all of it without truncation).

    Args:
        tab_id: The handle from open_tab.
        question: Optional focus question, same meaning as in `summarize`.

    Returns:
        A plain-text summary of the whole current page.
    """
    try:
        with httpx.Client() as client:
            payload = _snapshot_payload(client, tab_id)
    except Exception as e:  # noqa: BLE001
        log.warning("summarize_tab failed: %s", e)
        return f"Error reading tab {tab_id}: {e}. Open the tab again if needed."
    return _summarize_snapshot(payload["snapshot"], question, payload["url"])


def extract_tab(tab_id: str, schema: dict | str) -> str:
    """
    Extract structured data from the CURRENT page in an open tab according to a
    JSON Schema, using the same whole-page chunk-and-merge extractor as
    `extract`, but reading the live tab instead of opening a URL. Use this for
    named fields on a page you have navigated or interacted your way to.

    Args:
        tab_id: The handle from open_tab.
        schema: A JSON Schema describing the fields to extract (same shape as
            for `extract`).

    Returns:
        A JSON string with the extracted fields; missing fields are null.
    """
    try:
        with httpx.Client() as client:
            payload = _snapshot_payload(client, tab_id)
    except Exception as e:  # noqa: BLE001
        log.warning("extract_tab failed: %s", e)
        return f"Error reading tab {tab_id}: {e}. Open the tab again if needed."
    return _extract_snapshot(payload["snapshot"], schema, payload["url"])


# --- Action tools, style "separate": three intent-named tools -------------

def click(tab_id: str, ref: str = "") -> str:
    """
    Click an interactive element in an open tab, by its ref.

    The ref is an [eN] marker (like e42) from the tab's latest read_tab
    snapshot. Use this for links, buttons, checkboxes, and to submit a form
    that has a submit button. To submit a form that has no button, type into
    the field with submit=True, or press_key(tab_id, "Enter").

    Args:
        tab_id: The handle from open_tab.
        ref: The element ref to click, e.g. "e42".

    Returns:
        JSON with the resulting url and fresh ref count. Refs renumber after
        the click, so call read_tab again before your next action.
    """
    return _do_action("click", tab_id, ref, text="", key="", submit=False)


def type_into(tab_id: str, text: str, ref: str = "", submit: bool = False) -> str:
    """
    Type text into a form field in an open tab, by its ref.

    Args:
        tab_id: The handle from open_tab.
        ref: The field's element ref, e.g. "e7", from the latest read_tab.
        text: The text to type.
        submit: If true, press Enter after typing, which submits most search
            boxes and simple forms in one step. If the form needs a button
            instead, leave this false and click the submit button's ref.

    Returns:
        JSON with the resulting url and fresh ref count.
    """
    return _do_action("type", tab_id, ref, text=text, key="", submit=submit)


def press_key(tab_id: str, key: str) -> str:
    """
    Press a single key in an open tab (e.g. "Enter" to submit a focused
    form, "Tab" to move between fields, "Escape" to dismiss a dialog).

    Args:
        tab_id: The handle from open_tab.
        key: The key name, e.g. "Enter".

    Returns:
        JSON with the resulting url and fresh ref count.
    """
    return _do_action("press", tab_id, ref="", text="", key=key, submit=False)


def select_option(tab_id: str, value: str, ref: str = "") -> str:
    """
    Choose an option in a dropdown (a native <select> / combobox) in an open
    tab, by the dropdown's ref and the option's label or value.

    This is ONLY for <select> dropdowns. For radio buttons, checkboxes, links
    and ordinary buttons, use click instead. A radio "Large" or a checkbox
    "Onion" is clicked, not selected.

    Args:
        tab_id: The handle from open_tab.
        ref: The ref of the dropdown element (the combobox/select), from the
            latest read_tab. Note: if the dropdown has no [eN] ref in the
            snapshot, it cannot be selected.
        value: The option to choose, by its visible label or value
            (e.g. "Belgium (nl)").

    Returns:
        JSON with the resulting url and fresh ref count.
    """
    return _do_action("select", tab_id, ref, text="", key="", submit=False, value=value)


# --- Action tool, style "interact": one tool with an action enum ----------

def interact(tab_id: str, action: Literal["click", "type", "press", "select"],
             ref: str = "", text: str = "", key: str = "", submit: bool = False,
             value: str = "") -> str:
    """
    Perform one interaction on an open tab. This is the single-tool form of
    click / type / press / select, mirroring the browser's own dispatcher.

    Args:
        tab_id: The handle from open_tab.
        action: One of:
            "click"  - click the element at `ref` (a link, button, checkbox).
            "type"   - type `text` into the field at `ref`. Set submit=True to
                       press Enter afterwards (submits most search boxes).
            "press"  - press `key` (e.g. "Enter", "Tab", "Escape").
            "select" - choose `value` in the dropdown at `ref`.
        ref: The element ref for click/type/select, e.g. "e42".
        text: The text to type (action="type").
        key: The key to press (action="press").
        submit: For action="type", press Enter after typing.
        value: The option label/value to choose (action="select").

    Returns:
        JSON with the resulting url and fresh ref count. Refs renumber after
        every action, so call read_tab again before the next one.
    """
    return _do_action(action, tab_id, ref, text=text, key=key, submit=submit, value=value)


# --- Registration ---------------------------------------------------------
# The lifecycle and reader tools are always available. The action surface is
# chosen by config so we can A/B the three-tool and one-tool forms against
# the model without touching code. Both forms call the same _do_action, so
# this only changes what the model sees.
mcp.tool()(open_tab)
mcp.tool()(read_tab)
mcp.tool()(close_tab)
mcp.tool()(close_all_tabs)
mcp.tool()(summarize_tab)
mcp.tool()(extract_tab)

if ACTION_TOOL_STYLE == "interact":
    mcp.tool()(interact)
    log.info("action tool style: interact (1 action tool)")
else:
    mcp.tool()(click)
    mcp.tool()(type_into)
    mcp.tool()(press_key)
    mcp.tool()(select_option)
    log.info("action tool style: separate (click, type_into, press_key, select_option)")


def chat():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    chat()
