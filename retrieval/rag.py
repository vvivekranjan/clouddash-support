import json
import os
import numpy as np
import faiss
from models.kb import RetrievalResult
from retrieval.embedder import embed_query


class FAISSRetriever:
    """FAISS-based retriever for knowledge base chunks."""

    def __init__(self, index_path: str = "index/faiss.index",
                 metadata_path: str = "index/metadata.json"):
        """Load the FAISS index and metadata.

        Args:
            index_path: Path to the FAISS binary index file.
            metadata_path: Path to the chunk metadata JSON file.
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. "
                "Run 'python knowledge_base/ingest.py' first."
            )
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def retrieve(self, query: str, k: int = 3) -> list[RetrievalResult]:
        """Search for the top-k most relevant KB chunks.

        Args:
            query: The search query string.
            k: Number of results to return.

        Returns:
            List of RetrievalResult objects sorted by relevance.
        """
        vec = embed_query(query)
        scores, idxs = self.index.search(np.array(vec), k)

        results = []
        for rank, idx in enumerate(idxs[0]):
            if idx == -1:
                continue
            if idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            results.append(RetrievalResult(
                article_id=meta["article_id"],
                title=meta["title"],
                chunk=meta["chunk"],
                score=float(scores[0][rank]),
            ))
        return results

    def retrieve_with_context(self, query: str, conversation_summary: str = "",
                              k: int = 3) -> list[RetrievalResult]:
        """Retrieve with optional conversation context prepended to query."""
        if conversation_summary:
            enriched_query = f"{conversation_summary}\n\nCurrent question: {query}"
        else:
            enriched_query = query
        return self.retrieve(enriched_query, k=k)


# Module-level singleton
_retriever = None


def get_retriever(index_path: str = "index/faiss.index",
                  metadata_path: str = "index/metadata.json") -> FAISSRetriever:
    """Get or create the global FAISS retriever singleton."""
    global _retriever
    if _retriever is None:
        _retriever = FAISSRetriever(index_path, metadata_path)
    return _retriever
