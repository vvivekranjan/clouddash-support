import numpy as np
import structlog
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from models.kb import RetrievalResult
from retrieval.rag import FAISSRetriever
from retrieval.embedder import embed_query

logger = structlog.get_logger(__name__)

class HybridRetriever:
    """Combines BM25 lexical search with FAISS semantic search,
    then reranks with a cross-encoder."""

    def __init__(self, index_path: str = "index/faiss.index",
                 metadata_path: str = "index/metadata.json"):
        self.faiss_retriever = FAISSRetriever(index_path, metadata_path)
        self.metadata = self.faiss_retriever.metadata

        # Build BM25 index from chunk texts
        corpus = [m["chunk"] for m in self.metadata]
        tokenized_corpus = [doc.lower().split() for doc in corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.corpus = corpus
        
        # Load Cross-Encoder for reranking
        # This will download the model if not present
        logger.info("loading_cross_encoder", model="ms-marco-MiniLM-L-6-v2")
        self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def retrieve(self, query: str, k: int = 3,
                 candidate_count: int = 15) -> list[RetrievalResult]:
        """Hybrid retrieval: Fetch candidates then rerank.

        Args:
            query: Search query string.
            k: Number of results to return.
            candidate_count: Number of candidates to fetch from each retriever.

        Returns:
            List of top-k RetrievalResult objects.
        """
        # 1. Fetch candidates from FAISS
        vec = embed_query(query)
        faiss_k = min(candidate_count, len(self.metadata))
        faiss_scores, faiss_idxs = self.faiss_retriever.index.search(
            np.array(vec), faiss_k
        )
        
        faiss_candidates = []
        for rank, idx in enumerate(faiss_idxs[0]):
            if idx != -1:
                meta = self.metadata[idx]
                faiss_candidates.append(RetrievalResult(
                    article_id=meta["article_id"],
                    title=meta["title"],
                    chunk=meta["chunk"],
                    score=float(faiss_scores[0][rank])
                ))

        # 2. Fetch candidates from BM25
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_n_bm25_indices = np.argsort(bm25_scores)[::-1][:candidate_count]
        
        bm25_candidates = []
        for idx in top_n_bm25_indices:
            if bm25_scores[idx] <= 0:
                continue
            meta = self.metadata[idx]
            bm25_candidates.append(RetrievalResult(
                article_id=meta["article_id"],
                title=meta["title"],
                chunk=meta["chunk"],
                score=float(bm25_scores[idx])
            ))

        # 3. Combine and de-duplicate candidates
        all_candidates = {}
        for cand in faiss_candidates + bm25_candidates:
            all_candidates[cand.chunk] = cand
            
        candidate_list = list(all_candidates.values())
        
        if not candidate_list:
            return []

        # 4. Rerank with Cross-Encoder
        sentence_pairs = [[query, cand.chunk] for cand in candidate_list]
        rerank_scores = self.cross_encoder.predict(sentence_pairs)
        
        for i, score in enumerate(rerank_scores):
            candidate_list[i].score = float(score)
            
        # Sort by rerank score (descending)
        candidate_list.sort(key=lambda x: x.score, reverse=True)
        
        return candidate_list[:k]

    def retrieve_with_context(self, query: str, conversation_summary: str = "",
                               k: int = 3) -> list[RetrievalResult]:
        """Retrieve with optional conversation context prepended to query."""
        if conversation_summary:
            enriched_query = f"{conversation_summary}\n\nCurrent question: {query}"
        else:
            enriched_query = query
        return self.retrieve(enriched_query, k=k)

# Module-level singleton
_hybrid_retriever = None

def get_hybrid_retriever(index_path: str = "index/faiss.index",
                         metadata_path: str = "index/metadata.json") -> HybridRetriever:
    """Get or create the global Hybrid retriever singleton."""
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever(index_path, metadata_path)
    return _hybrid_retriever
