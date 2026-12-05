"""Step 2 - turn text into vectors.

Preferred: all-MiniLM-L6-v2 through `fastembed` (ONNX, no PyTorch, deploys easily).
Alternative: the same model through `sentence-transformers` if that is installed.
Last resort (only so the app never crashes): TF-IDF vectors. The UI warns when
this fallback is active, because it is NOT a semantic embedding model.
"""
import pickle
from pathlib import Path

import numpy as np

from . import config


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class FastEmbedder:
    name = "all-MiniLM-L6-v2 (fastembed/ONNX)"
    default_min_score = config.MIN_SCORE

    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=config.EMBED_MODEL)

    def encode(self, texts):
        return _normalize(np.array(list(self.model.embed(list(texts)))))


class SbertEmbedder:
    name = "all-MiniLM-L6-v2 (sentence-transformers)"
    default_min_score = config.MIN_SCORE

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, texts):
        return _normalize(self.model.encode(list(texts), show_progress_bar=False))


class TfidfEmbedder:
    """Fallback only. Needs fit() on the corpus; saved next to the index."""
    name = "TF-IDF fallback (NOT semantic)"
    default_min_score = 0.12

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                                   stop_words="english", min_df=1)

    def fit(self, texts):
        self.vec.fit(list(texts))
        return self

    def encode(self, texts):
        return _normalize(self.vec.transform(list(texts)).toarray())

    def save(self, folder: Path):
        with open(Path(folder) / "tfidf.pkl", "wb") as f:
            pickle.dump(self.vec, f)

    @classmethod
    def load(cls, folder: Path):
        obj = cls()
        with open(Path(folder) / "tfidf.pkl", "rb") as f:
            obj.vec = pickle.load(f)
        return obj


def get_embedder(kind: str = None):
    """kind: 'fastembed' | 'sbert' | 'tfidf' | None (auto: best available)."""
    order = [kind] if kind else ["fastembed", "sbert", "tfidf"]
    last_err = None
    for k in order:
        try:
            if k == "fastembed":
                return FastEmbedder()
            if k == "sbert":
                return SbertEmbedder()
            if k == "tfidf":
                return TfidfEmbedder()
        except Exception as e:          # package missing, model download failed...
            last_err = e
            print(f"[embeddings] {k} unavailable: {e}")
    raise RuntimeError(f"No embedder could be loaded: {last_err}")
