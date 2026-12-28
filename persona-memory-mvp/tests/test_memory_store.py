from pathlib import Path

from memory_store import MemoryStore
from fastapi.testclient import TestClient
from app import app


def test_add_and_search_memory(tmp_path: Path):
    store = MemoryStore(tmp_path / "test.sqlite3")
    store.add(
        "I prefer Python and FastAPI for backend projects.",
        ["Python", "FastAPI", "backend"],
        "2026-12-28T12:00:00+00:00",
    )

    results = store.search("Python backend")

    assert results
    assert results[0]["text"].startswith("I prefer Python")
    store.close()


def test_entity_extraction():
    entities = MemoryStore.extract_entities(
        "I use FastAPI and Python for a backend project."
    )
    assert "fastapi" in entities
    assert "python" in entities
    assert "backend" in entities


def test_api_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
