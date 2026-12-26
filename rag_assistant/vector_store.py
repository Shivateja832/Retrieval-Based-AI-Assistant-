from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_assistant.chunking import split_into_chunks


class MaintenanceVectorStore:
    def __init__(self, persist_directory: Path, embedding_client, chunk_words: int, chunk_overlap: int):
        persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        embedding_model = getattr(embedding_client, "embedding_model", None)
        metadata = {"hnsw:space": "cosine"}
        if embedding_model:
            metadata["embedding_model"] = embedding_model
        self.collection = self.client.get_or_create_collection(
            name="maintenance_knowledge",
            metadata=metadata,
        )
        current_metadata = self.collection.metadata or {}
        if embedding_model and current_metadata.get("embedding_model") not in (None, embedding_model):
            self.client.delete_collection(name="maintenance_knowledge")
            self.collection = self.client.get_or_create_collection(
                name="maintenance_knowledge",
                metadata=metadata,
            )
        elif embedding_model and "embedding_model" not in current_metadata:
            self.collection.modify(metadata=metadata)
        self.embedding_client = embedding_client
        self.chunk_words = chunk_words
        self.chunk_overlap = chunk_overlap

    def sync_documents(self, documents_dir: Path) -> int:
        paths = sorted(documents_dir.glob("*.md"))
        desired: dict[str, tuple[str, dict[str, str | int]]] = {}
        for path in paths:
            source = path.name
            text = path.read_text(encoding="utf-8").strip()
            for chunk in split_into_chunks(text, self.chunk_words, self.chunk_overlap):
                chunk_id = f"{source}:{chunk.index}"
                desired[chunk_id] = (
                    chunk.text,
                    {"source": source, "chunk_index": chunk.index},
                )

        current = self.collection.get(include=["documents"])
        current_documents = dict(zip(current["ids"], current["documents"] or []))
        current_ids = set(current["ids"])
        desired_ids = set(desired)
        stale_ids = current_ids - desired_ids

        changed_ids = [
            chunk_id
            for chunk_id, (text, _) in desired.items()
            if current_documents.get(chunk_id) != text
        ]
        if changed_ids:
            texts = [desired[chunk_id][0] for chunk_id in changed_ids]
            embeddings = self.embedding_client.embed(texts)
            if len(embeddings) != len(texts):
                raise ValueError("Embedding count does not match the number of document chunks.")
            self.collection.upsert(
                ids=changed_ids,
                documents=texts,
                metadatas=[desired[chunk_id][1] for chunk_id in changed_ids],
                embeddings=embeddings,
            )
        if stale_ids:
            self.collection.delete(ids=sorted(stale_ids))
        return len(desired)

    def search(self, query: str, limit: int, max_cosine_distance: float) -> list[dict[str, str | int | float]]:
        query_embedding = self.embedding_client.embed([query])
        if len(query_embedding) != 1:
            raise ValueError("Embedding service did not return one query embedding.")
        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )
        matches = []
        for document, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            if distance <= max_cosine_distance:
                matches.append(
                    {
                        "text": document,
                        "source": metadata["source"],
                        "chunk_index": metadata["chunk_index"],
                        "distance": distance,
                    }
                )
        return matches
