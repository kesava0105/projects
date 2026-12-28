from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from memory_store import MemoryStore


DATABASE_PATH = Path(__file__).resolve().parent / "data" / "memories.sqlite3"
store = MemoryStore(DATABASE_PATH)


class MemoryInput(BaseModel):
    text: str = Field(min_length=3)
    entities: list[str] = Field(default_factory=list)


@asynccontextmanager
async def lifespan(application: FastAPI):
    yield
    store.close()


app = FastAPI(
    title="Persona Memory MVP",
    description="Hybrid graph-vector retrieval for personal memory.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "database": str(DATABASE_PATH)}


@app.post("/memories")
def add_memory(memory: MemoryInput):
    timestamp = datetime.now(timezone.utc).isoformat()
    entities = memory.entities or store.extract_entities(memory.text)
    return store.add(memory.text, entities, timestamp)


@app.get("/memories")
def list_memories():
    return store.list_memories()


@app.get("/search")
def search(query: str = Query(min_length=2), limit: int = Query(default=5, ge=1, le=20)):
    return store.search(query, limit)
