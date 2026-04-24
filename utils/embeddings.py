import logging
import re
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

LOGGER = logging.getLogger(__name__)
MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer | None:
    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception as exc:
        LOGGER.exception("Failed to load sentence-transformers model %s: %s", MODEL_NAME, exc)
        return None


def embed_text(text: str) -> np.ndarray | None:
    if not text or not text.strip():
        LOGGER.error("Cannot embed empty text.")
        return None
    model = get_embedding_model()
    if model is None:
        return None
    try:
        embedding = model.encode([text], normalize_embeddings=True)
        return np.asarray(embedding[0], dtype=float)
    except Exception as exc:
        LOGGER.exception("Failed to embed text: %s", exc)
        return None


def semantic_similarity(text_a: str, text_b: str) -> float:
    """Return cosine similarity as a 0-100 score, with a lexical fallback."""
    try:
        emb_a = embed_text(text_a)
        emb_b = embed_text(text_b)
        if emb_a is None or emb_b is None:
            return lexical_similarity(text_a, text_b)
        score = cosine_similarity([emb_a], [emb_b])[0][0]
        return round(max(0.0, min(1.0, float(score))) * 100, 2)
    except Exception as exc:
        LOGGER.exception("Failed to compute semantic similarity: %s", exc)
        return lexical_similarity(text_a, text_b)


def lexical_similarity(text_a: str, text_b: str) -> float:
    try:
        tokens_a = tokenize(text_a)
        tokens_b = tokenize(text_b)
        if not tokens_a or not tokens_b:
            return 0.0
        overlap = tokens_a.intersection(tokens_b)
        union = tokens_a.union(tokens_b)
        return round((len(overlap) / len(union)) * 100, 2)
    except Exception as exc:
        LOGGER.exception("Failed to compute lexical similarity fallback: %s", exc)
        return 0.0


def tokenize(text: str) -> set[str]:
    stopwords = {
        "and", "or", "the", "a", "an", "to", "for", "with", "of", "in", "on", "by", "as",
        "is", "are", "be", "this", "that", "role", "skills", "required", "experience", "years",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9+#.]+", text.lower())
        if len(token) > 1 and token not in stopwords
    }
