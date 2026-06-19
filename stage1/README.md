# Stage 1 — camofox-browser and SearXNG in Docker

This stage has no Python. It stands up the two local services the agent
talks to in the later stages:

- **camofox-browser** on port 9500 (the stealth browser behind the
  reader, tab, and action tools)
- **SearXNG** on port 8090 (the search engine behind `search`)

These ports match `config.toml` at the repo root, so once both containers
are healthy the agent and the workflow runner find them with no extra
configuration.

> If you already have a SearXNG or camofox from an earlier part of this
> series running on the same ports, stop those first so the ports are
> free for this compose.

## Build the camofox image

The upstream camofox-browser repo does not ship a Docker Hub image, and
the default `Dockerfile` expects pre-downloaded binaries. Use
`Dockerfile.ci` instead, which downloads everything at build time:

```bash
git clone https://github.com/jo-inc/camofox-browser
cd camofox-browser
docker build -f Dockerfile.ci -t camofox-browser:latest .
cd ..
```

The first build takes a while (the Camoufox binary is large).

## Run both services

From this directory (`stage1/`):

```bash
docker compose up -d
docker compose logs -f
```

Wait for camofox to report it has started and for the SearXNG startup
banner, then Ctrl+C out of the log view. The compose file bind-mounts
`./searxng/settings.yml`, so the JSON API is on and the rate limiter is
off from the first run, no manual editing needed.

## Verify

```bash
curl http://localhost:9500/health
curl "http://localhost:8090/search?q=ollama&format=json" | head -c 500
```

Both should return JSON. If SearXNG returns HTML, the settings bind-mount
did not apply; check that `./searxng/settings.yml` exists.

## Tear down

```bash
docker compose down
```
