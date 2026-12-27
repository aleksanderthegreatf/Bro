# Bro

A ~10M-parameter char transformer trained from scratch in pure numpy on a
1GB corpus. Trains 700-step chunks, auto-commits, chains itself 24/7 until
exactly 1,000,000 steps.

## Web search agent

Once trained, Bro can search the web. `src/bro/agent.py` wraps the model
with tool markers it learned from `corpus/part10.txt`:

- `[WIKI: query]` — Wikipedia (search + intro extract)
- `[WIKIDATA: entity]` — structured facts (populations, heights, dates)
- `[YOUTUBE: query]` — fresh video/news signal
- `[PHYS: query]` — Phys.org science news (direct scrape, Google News RSS fallback)
- `[SEARCH: query]` — general web via DuckDuckGo Lite

Usage (needs a trained checkpoint):

```bash
PYTHONPATH=src python3 -m bro.agent "who wrote Hamlet?"
PYTHONPATH=src python3 -m bro.agent            # chat mode
```

## Web chat (Render)

`serve.py` serves a chat UI at `/` and a JSON API at `POST /chat`. On boot it
downloads the live checkpoint from the `training` release (falls back to a
fresh model if none exists yet).

- **Build command:** `pip install numpy`
- **Start command:** `python serve.py` (adds `src/` to its own path — no env vars needed)
- Runtime: Python 3.12, port from `PORT` env var

## Training

The chain ignites daily at 7pm Sydney (cron `0 8 * * *`) and each run trains
700 steps, commits, waits 5 minutes, and dispatches the next — until the
checkpoint counter reaches exactly 1,000,000. Adam momentum persists across
chunks (release assets), so the run behaves like one unbroken session.
