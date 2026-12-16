import hashlib
from pathlib import Path

import chromadb

from .loader import Chunk
from .llm import embed_query, embed_texts

DB_PATH = str(Path(__file__).resolve().parent.parent / "chroma_db")
COLLECTION = "documents"


class Store:
    def __init__(self, path: str = DB_PATH):
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _doc_id(source: str) -> str:
        return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self.delete_document(chunks[0].source)
        doc_id = self._doc_id(chunks[0].source)
        self.collection.add(
            ids=[f"{doc_id}-{i}" for i in range(len(chunks))],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
            embeddings=embed_texts([c.text for c in chunks]),
        )
        return len(chunks)

    def query(self, question: str, k: int = 5) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []
        result = self.collection.query(
            query_embeddings=[embed_query(question)],
            n_results=min(k, count),
        )
        hits = []
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                {
                    "text": text,
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "score": round(1 - distance, 4),
                }
            )
        return hits

    def list_documents(self) -> list[dict]:
        data = self.collection.get(include=["metadatas"])
        counts: dict[str, dict] = {}
        for metadata in data["metadatas"]:
            source = metadata["source"]
            entry = counts.setdefault(source, {"source": source, "chunks": 0, "pages": set()})
            entry["chunks"] += 1
            entry["pages"].add(metadata["page"])
        return [
            {"source": e["source"], "chunks": e["chunks"], "pages": len(e["pages"])}
            for e in counts.values()
        ]

    def delete_document(self, source: str) -> int:
        existing = self.collection.get(where={"source": source})
        ids = existing["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)
