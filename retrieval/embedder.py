import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_CACHE = {}


def get_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Get or create a cached SentenceTransformer model."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2",
                batch_size: int = 32) -> np.ndarray:
    """Embed a list of texts into vectors using SentenceTransformers.

    Args:
        texts: List of text strings to embed.
        model_name: Name of the SentenceTransformer model.
        batch_size: Batch size for encoding.

    Returns:
        numpy array of shape (len(texts), embedding_dim).
    """
    model = get_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 100,
    )
    return np.array(embeddings, dtype=np.float32)


def embed_query(query: str, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Embed a single query string."""
    model = get_model(model_name)
    embedding = model.encode([query], normalize_embeddings=True)
    return np.array(embedding, dtype=np.float32)
