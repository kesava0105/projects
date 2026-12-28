# Personal Memory Graph (Prototype)

A local-first prototype for storing short memories and retrieving them with a combination of TF-IDF similarity and explicit entity relationships.

## How retrieval works

1. Store the memory text, timestamp, and supplied or heuristically extracted entities in SQLite.
2. Build TF-IDF vectors for stored memories and the incoming query.
3. Build a memory/entity graph and identify memories connected to query terms.
4. Rank by TF-IDF cosine similarity, adding a small fixed bonus for an exact entity match.

This is a transparent retrieval baseline—not a large language model, dense embedding model, or production agent-memory system.

## What it includes

- SQLite-backed memory storage
- TF-IDF text retrieval
- A NetworkX bipartite memory/entity graph
- Optional entity input and simple regex-based entity extraction
- FastAPI endpoints, tests, Dockerfile, and GitHub Actions CI

## Run locally

Python 3.11 or newer is required. From this project directory:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn app:app --reload --port 8001
~~~

On macOS/Linux, activate the environment with source .venv/bin/activate.

Open [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs) for the interactive API. Runtime data is written to data/memories.sqlite3 and is intentionally not tracked in Git.

## API

- GET /health — confirms the API is responding
- POST /memories — saves text and optional entities
- GET /memories — lists stored memories
- GET /search?query=Python&limit=5 — returns ranked memories

Example: add a memory

~~~powershell
$body = @{
  text = "I prefer Python and FastAPI for backend projects."
  entities = @("Python", "FastAPI", "backend")
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8001/memories" -Method Post -ContentType "application/json" -Body $body
~~~

Example: search memories

~~~powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8001/search?query=Python%20backend&limit=5"
~~~

## Docker

From this directory:

~~~powershell
docker build -t persona-memory-mvp .
docker run --rm -p 8001:8001 persona-memory-mvp
~~~

## Tests

~~~powershell
python -m pytest -q
~~~

## Limitations and privacy

- TF-IDF is lexical and can miss semantic matches that use different wording.
- Entity extraction is heuristic; callers can supply entities explicitly.
- The vectorizer and graph are rebuilt for each search, so this is intended for small local datasets.
- There is no authentication or multi-user isolation. Do not expose it publicly or enter sensitive personal data.
