from dataclasses import dataclass
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

from .ingestion import DocumentChunk


@dataclass
class SearchResult:
    text: str
    doc_name: str
    page_number: int
    chunk_id: str
    distance: float

    @property
    def source_reference(self) -> str:
        return f"{self.doc_name} (Page {self.page_number})"


class Retriever:
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        persist_dir: Path = Path("./chroma_db"),
        collection_name: str = "nexla_documents",
    ):
        self._embedder = SentenceTransformer(embedding_model)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._collection_name = collection_name

    @property
    def document_count(self) -> int:
        return self._collection.count()

    @property
    def is_indexed(self) -> bool:
        return self.document_count > 0

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0

        # Check existing chunk IDs to avoid re-embedding duplicate data
        existing_ids = set()
        if self.is_indexed:
            try:
                res = self._collection.get(ids=[c.chunk_id for c in chunks], include=[])
                existing_ids = set(res["ids"])
            except Exception:
                pass

        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new_chunks:
            return 0

        print(f"Embedding {len(new_chunks)} new chunks with sentence-transformers...")
        texts = [c.text for c in new_chunks]
        embeddings = self._embedder.encode(texts, show_progress_bar=True).tolist()

        ids = [c.chunk_id for c in new_chunks]
        metadatas = [
            {
                "doc_name": c.doc_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "total_pages": c.total_pages,
                "source_reference": c.source_reference,
            }
            for c in new_chunks
        ]

        # Batch upsert to prevent ChromaDB payload overflow
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            self._collection.upsert(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                documents=texts[i:end],
                metadatas=metadatas[i:end],
            )

        return len(new_chunks)

    def search(self, query: str, top_k: int = 5, doc_name_filter: str | None = None) -> list[SearchResult]:
        if not self.is_indexed:
            return []

        query_embedding = self._embedder.encode(query).tolist()
        where_filter = {"doc_name": doc_name_filter} if doc_name_filter else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.document_count),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                search_results.append(
                    SearchResult(
                        text=results["documents"][0][i],
                        doc_name=results["metadatas"][0][i]["doc_name"],
                        page_number=results["metadatas"][0][i]["page_number"],
                        chunk_id=chunk_id,
                        distance=results["distances"][0][i],
                    )
                )

        return search_results

    def get_indexed_documents(self) -> list[dict]:
        if not self.is_indexed:
            return []

        all_data = self._collection.get(include=["metadatas"])
        doc_info = {}

        for meta in all_data["metadatas"]:
            name = meta["doc_name"]
            if name not in doc_info:
                doc_info[name] = {
                    "doc_name": name,
                    "total_pages": meta["total_pages"],
                    "chunk_count": 0,
                }
            doc_info[name]["chunk_count"] += 1

        return sorted(doc_info.values(), key=lambda x: x["doc_name"])
