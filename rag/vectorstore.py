"""Step 3 - store vectors and search them.

FAISS `IndexFlatIP` = exact inner-product search. Our vectors are L2-normalised,
so inner product == cosine similarity (1.0 = identical meaning, ~0 = unrelated).
For ~250 chunks exact search is instant, so no approximate index is needed.
If FAISS is not installed we fall back to plain NumPy with identical results.
"""
import json
from pathlib import Path

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: list):
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.chunks = chunks
        self.backend = "FAISS IndexFlatIP" if faiss is not None else "NumPy cosine"
        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)

    def search(self, qvec: np.ndarray, k: int):
        """Return [(chunk, score), ...] best first."""
        q = np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32")
        k = min(k, len(self.chunks))
        if faiss is not None:
            scores, ids = self.index.search(q, k)
            scores, ids = scores[0], ids[0]
        else:
            sims = (self.vectors @ q[0])
            ids = np.argsort(-sims)[:k]
            scores = sims[ids]
        return [(self.chunks[i], float(s)) for i, s in zip(ids, scores) if i >= 0]

    # ---- persistence ----
    def save(self, folder: Path, meta: dict):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path):
        folder = Path(folder)
        vectors = np.load(folder / "vectors.npy")
        chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        return cls(vectors, chunks), meta
