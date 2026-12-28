# Persona Memory MVP

A lightweight personal memory system combining:

- TF-IDF semantic/vector retrieval
- A NetworkX bipartite memory/entity graph
- Entity-based graph expansion
- SQLite persistence
- FastAPI endpoints

This MVP establishes the architecture without requiring Neo4j or a hosted vector database.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs`.

## API endpoints

- `GET /health` - API and database readiness
- `POST /memories` - add text and optional entities
- `GET /memories` - list persisted memories
- `GET /search?query=...&limit=5` - retrieve memories with semantic and graph scores

## Docker

```powershell
docker build -t persona-memory-mvp .
docker run --rm -p 8001:8001 persona-memory-mvp
```

## Test

```powershell
python -m pytest -q
```

## Interview summary

This project demonstrates a local-first hybrid retrieval system: TF-IDF retrieval provides semantic candidates, SQLite provides durable storage, and a memory/entity graph enables relationship-based expansion.

## Example memory

```json
{
  "text": "I prefer Python and FastAPI for backend projects.",
  "entities": ["Python", "FastAPI", "backend"]
}
```
