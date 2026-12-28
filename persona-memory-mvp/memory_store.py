import sqlite3
import re
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MemoryStore:
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                entities TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_entities (
                memory_id INTEGER NOT NULL,
                entity TEXT NOT NULL,
                FOREIGN KEY(memory_id) REFERENCES memories(id)
            )
            """
        )
        self.connection.commit()

    def add(self, text: str, entities: list[str], timestamp: str) -> dict:
        cleaned_entities = sorted({entity.strip().lower() for entity in entities if entity.strip()})
        cursor = self.connection.execute(
            "INSERT INTO memories(text, entities, timestamp) VALUES (?, ?, ?)",
            (text.strip(), ",".join(cleaned_entities), timestamp),
        )
        memory_id = cursor.lastrowid
        self.connection.executemany(
            "INSERT INTO memory_entities(memory_id, entity) VALUES (?, ?)",
            [(memory_id, entity) for entity in cleaned_entities],
        )
        self.connection.commit()
        return {
            "id": memory_id,
            "text": text.strip(),
            "entities": cleaned_entities,
            "timestamp": timestamp,
        }

    @staticmethod
    def extract_entities(text: str) -> list[str]:
        known_terms = re.findall(r"\b[A-Za-z][A-Za-z0-9_.#+-]*\b", text)
        stop_words = {
            "a", "an", "and", "at", "for", "from", "i", "in", "is", "of",
            "on", "or", "the", "to", "with", "my", "me", "this", "that",
        }
        entities = []
        for term in known_terms:
            normalized = term.lower()
            if len(normalized) >= 3 and normalized not in stop_words:
                entities.append(normalized)
        return sorted(set(entities))

    def list_memories(self) -> list[dict]:
        rows = self.connection.execute(
            "SELECT id, text, entities, timestamp FROM memories ORDER BY id"
        ).fetchall()
        return [
            {
                "id": row["id"],
                "text": row["text"],
                "entities": row["entities"].split(",") if row["entities"] else [],
                "timestamp": row["timestamp"],
            }
            for row in rows
        ]

    def search(self, query: str, limit: int = 5) -> list[dict]:
        memories = self.list_memories()
        if not memories:
            return []

        texts = [memory["text"] for memory in memories]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(texts + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()

        graph = nx.Graph()
        for memory in memories:
            graph.add_node(f"memory:{memory['id']}")
            for entity in memory["entities"]:
                graph.add_node(f"entity:{entity}")
                graph.add_edge(f"memory:{memory['id']}", f"entity:{entity}")

        entity_expansion = {
            entity.lower()
            for entity in query.replace(",", " ").split()
            if len(entity) > 2
        }
        expanded_ids = set()
        for entity in entity_expansion:
            entity_node = f"entity:{entity}"
            if graph.has_node(entity_node):
                expanded_ids.update(
                    int(node.split(":")[1])
                    for node in graph.neighbors(entity_node)
                    if node.startswith("memory:")
                )

        ranked = []
        for index, memory in enumerate(memories):
            graph_bonus = 0.15 if memory["id"] in expanded_ids else 0.0
            ranked.append((float(scores[index]) + graph_bonus, memory))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            {**memory, "score": round(score, 6)}
            for score, memory in ranked[:limit]
        ]

    def close(self):
        self.connection.close()
