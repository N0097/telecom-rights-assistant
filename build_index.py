"""Offline indexing step.  Run:  python build_index.py
Optional: --chunk-size 800 --overlap 150 --embedder fastembed|sbert|tfidf
(The app also builds the index automatically on first start if it is missing.)"""
import argparse

from rag.pipeline import build_index

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument("--embedder", choices=["fastembed", "sbert", "tfidf"], default=None)
    a = ap.parse_args()
    build_index(chunk_size=a.chunk_size, overlap=a.overlap, embedder_kind=a.embedder)
