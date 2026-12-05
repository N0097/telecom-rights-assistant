"""The full RAG pipeline:  question -> retrieve -> (decline?) -> generate -> check -> answer.

    build_index()          offline step: chunk + embed + store
    RAGPipeline.ask(q)     online step: retrieve + generate + safety checks
"""
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

from . import config
from .embeddings import TfidfEmbedder, get_embedder
from .ingest import build_chunks, load_documents
from .llm import LLMClient, LLMError
from .prompts import PROMPTS, QUERY_UNDERSTANDING, REFUSAL_MARKER, build_context
from .vectorstore import VectorStore


# --------------------------------------------------------------------------- index
def _kind_of(embedder) -> str:
    return {"FastEmbedder": "fastembed", "SbertEmbedder": "sbert", "TfidfEmbedder": "tfidf"}[type(embedder).__name__]


def corpus_signature(chunk_size, overlap) -> str:
    h = hashlib.sha1(f"{chunk_size}|{overlap}|{config.EMBED_MODEL}".encode())
    for d in load_documents():
        h.update(d["text"].encode("utf-8", "ignore"))
    return h.hexdigest()


def build_store(chunks, embedder):
    """Embed chunks and return a VectorStore (no disk). Used by the ablation too."""
    texts = [c["embed_text"] for c in chunks]
    if isinstance(embedder, TfidfEmbedder):
        embedder.fit(texts)
    return VectorStore(embedder.encode(texts), chunks)


def build_index(index_dir=None, chunk_size=None, overlap=None, embedder_kind=None, verbose=True):
    """Offline: chunk -> embed -> store -> save. Returns (store, meta, embedder)."""
    index_dir = index_dir or config.INDEX_DIR
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    docs = load_documents()
    chunks = build_chunks(chunk_size, overlap, docs)
    if not chunks:
        raise RuntimeError(f"No documents found in {config.DOCS_DIR}")
    embedder = get_embedder(embedder_kind)
    store = build_store(chunks, embedder)
    meta = {
        "embedder": embedder.name, "embedder_kind": _kind_of(embedder),
        "default_min_score": embedder.default_min_score,
        "chunk_size": chunk_size, "overlap": overlap,
        "n_docs": len(docs), "n_chunks": len(chunks), "backend": store.backend,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "signature": corpus_signature(chunk_size, overlap),
    }
    store.save(index_dir, meta)
    if isinstance(embedder, TfidfEmbedder):
        embedder.save(index_dir)
    if verbose:
        print(f"[index] {meta['n_docs']} docs -> {meta['n_chunks']} chunks | {meta['embedder']} | {meta['backend']}")
    return store, meta, embedder


# --------------------------------------------------------------------------- answer object
@dataclass
class Answer:
    question: str
    status: str                       # answered | declined | retrieval_only | error | empty
    text: str = ""
    sources: List[dict] = field(default_factory=list)   # each has n, title, section, url, date, score, text, cited
    top_score: float = 0.0
    reason: str = ""                  # why declined / what went wrong
    warnings: List[str] = field(default_factory=list)
    retrieval_ms: int = 0
    llm_ms: int = 0
    model: str = ""
    rewrite: str = ""


NUM = re.compile(r"\d[\d,]*\.?\d*")


WORDS = {"ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15", "twenty": "20", "thirty": "30",
         "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90", "hundred": "100"}


def _numbers(text: str):
    """Numbers with >=2 digits (or decimals), commas stripped. Used for the groundedness check.
    Number words ("ten-digit") count as their digits, so a model writing "10-digit" is not flagged."""
    out = set()
    for w, d in WORDS.items():
        if re.search(rf"\b{w}\b", text, re.I):
            out.add(d)
    for m in NUM.findall(text):
        m = m.replace(",", "").rstrip(".")
        if len(m.replace(".", "")) >= 2 or "." in m:
            out.add(m)
    return out


# --------------------------------------------------------------------------- pipeline
RRF_K = 60          # reciprocal-rank-fusion constant (standard value from the RRF paper)
STRONG_MATCH = 0.58   # dense cosine above which the topic check cannot override the documents
CANDIDATES = 20     # how many candidates each retriever contributes before fusion


class RAGPipeline:
    """Hybrid retrieval: dense (MiniLM + FAISS) and sparse (TF-IDF keywords), fused with
    reciprocal rank fusion. Dense catches meaning ("switch operator" ~ "port"), sparse catches
    exact terms ("UPC", "1909", "CEIR"). The decline gate uses the dense cosine score."""

    def __init__(self, store, meta, embedder, llm: Optional[LLMClient] = None,
                 top_k=None, min_score=None, prompt_version=None, query_gate=None, mode=None):
        self.store, self.meta, self.embedder, self.llm = store, meta, embedder, llm
        self.query_gate = config.QUERY_GATE if query_gate is None else query_gate
        self.top_k = top_k or config.TOP_K
        self.mode = mode or config.RETRIEVAL_MODE            # hybrid | dense | sparse
        if min_score is not None:
            self.min_score = min_score
        elif os.getenv("MIN_SCORE"):                 # explicit override wins
            self.min_score = float(os.getenv("MIN_SCORE"))
        else:                                        # each embedder has its own sensible default
            self.min_score = embedder.default_min_score
        self.prompt_version = prompt_version or config.PROMPT_VERSION
        # sparse keyword index over the same chunks
        texts = [c["embed_text"] for c in store.chunks]
        if isinstance(embedder, TfidfEmbedder):
            self.sparse = embedder
        else:
            self.sparse = TfidfEmbedder().fit(texts)
        self.sparse_vecs = self.sparse.encode(texts)

    @classmethod
    def load_or_build(cls, llm="auto", **kw):
        """Load the saved index; (re)build it if missing or out of date."""
        idx = config.INDEX_DIR
        store = meta = embedder = None
        try:
            store, meta = VectorStore.load(idx)
            current = corpus_signature(meta["chunk_size"], meta["overlap"])
            if meta.get("signature") != current:
                raise ValueError("documents changed")
            embedder = TfidfEmbedder.load(idx) if meta["embedder_kind"] == "tfidf" else get_embedder(meta["embedder_kind"])
        except Exception as e:
            print(f"[pipeline] building index ({type(e).__name__}: {e})")
            store, meta, embedder = build_index()
        if llm == "auto":
            llm = LLMClient.from_env()
        return cls(store, meta, embedder, llm, **kw)

    # ---- retrieval ----
    def _scores(self, text):
        """Dense cosine and sparse cosine of every chunk for one query text."""
        import numpy as np
        dense = self.store.vectors @ self.embedder.encode([text])[0]
        sparse = self.sparse_vecs @ self.sparse.encode([text])[0]
        return np.asarray(dense), np.asarray(sparse)

    def retrieve(self, question, k=None, mode=None, extra_queries=()):
        """Return [(chunk, score)] best first. score = dense cosine (sparse cosine in sparse mode).
        With extra_queries (LLM rewrites), each query votes through RRF and the best score is kept."""
        import numpy as np
        k, mode = k or self.top_k, mode or self.mode
        n = len(self.store.chunks)
        fused, best_dense, best_sparse = np.zeros(n), np.zeros(n), np.zeros(n)
        for text in [question, *[x for x in extra_queries if x]]:
            dense, sparse = self._scores(text)
            best_dense, best_sparse = np.maximum(best_dense, dense), np.maximum(best_sparse, sparse)
            if mode in ("dense", "hybrid"):
                # the FAISS index gives the dense candidate list
                for rank, (c, _s) in enumerate(self.store.search(self.embedder.encode([text])[0], CANDIDATES)):
                    fused[self._idx[c["chunk_id"]]] += 1.0 / (RRF_K + rank + 1)
            if mode in ("sparse", "hybrid"):
                for rank, i in enumerate(np.argsort(-sparse)[:CANDIDATES]):
                    if sparse[i] > 0:
                        fused[i] += 1.0 / (RRF_K + rank + 1)
        order = [i for i in np.argsort(-fused)[:k] if fused[i] > 0]
        score = best_sparse if mode == "sparse" else best_dense
        return [(self.store.chunks[i], float(score[i])) for i in order]

    @property
    def _idx(self):
        if not hasattr(self, "_idx_cache"):
            self._idx_cache = {c["chunk_id"]: i for i, c in enumerate(self.store.chunks)}
        return self._idx_cache

    def understand(self, q, history=None):
        """Gate 0: LLM topic check, a self-contained version of the question (using the conversation),
        and up to 3 search rewrites in the documents' own words. Fails open."""
        if self.llm is None or not self.query_gate:
            return True, [], q
        convo = ""
        if history:
            convo = "Conversation so far:\n" + "\n".join(f"{r}: {t[:300]}" for r, t in history[-4:]) + "\n\n"
        try:
            raw = self.llm.chat(QUERY_UNDERSTANDING, convo + "Latest question: " + json.dumps(q, ensure_ascii=False), max_tokens=300)
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            qs = j.get("queries") or [j.get("search_query", "")]
            qs = [str(x)[:200] for x in qs if isinstance(x, str) and x.strip()][:3]
            standalone = str(j.get("standalone") or q)[:config.MAX_QUESTION_CHARS] if history else q
            return j.get("in_scope", True) is not False, qs, standalone
        except Exception:
            return True, [], q

    # ---- full question answering ----
    def ask(self, question: str, top_k=None, history=None) -> Answer:
        q = (question or "").strip()
        if len(q) < 3:
            return Answer(question=q, status="empty", reason="Please type a question (at least a few words).")
        q = q[: config.MAX_QUESTION_CHARS]

        in_scope, rewrites, standalone = self.understand(q, history)

        t0 = time.time()
        try:
            hits = self.retrieve(standalone, top_k or self.top_k, extra_queries=rewrites)
        except Exception as e:
            return Answer(question=q, status="error", reason=f"Retrieval failed: {e}")
        ans = Answer(question=q, status="answered", retrieval_ms=int((time.time() - t0) * 1000))
        ans.rewrite = " | ".join(rewrites)
        ans.top_score = max((s for _, s in hits), default=0.0)
        ans.sources = [self._src(i, c, s) for i, (c, s) in enumerate(hits, start=1)]

        # The topic check is a cheap LLM call and can be wrong on plain internet/telecom terms
        # (it once declined "Mbps vs MB/s"). If the documents match the question very strongly,
        # trust the documents and let the later gates decide.
        if not in_scope and ans.top_score >= STRONG_MATCH:
            in_scope = True
        if not in_scope:
            ans.status, ans.text = "declined", config.DECLINE_MESSAGE
            ans.reason = "The query-understanding step judged this question outside the chatbot's topics."
            return ans

        # Gate 1: retrieval score. Nothing relevant -> decline, do not even call the LLM.
        threshold = self.min_score if self.mode != "sparse" else 0.12
        if not hits or ans.top_score < threshold:
            ans.status, ans.text = "declined", config.DECLINE_MESSAGE
            ans.reason = f"Best match score {ans.top_score:.2f} is below the threshold {threshold:.2f}."
            return ans

        # No LLM configured -> still useful: show the retrieved passages (retrieval-only mode).
        if self.llm is None:
            ans.status = "retrieval_only"
            ans.text = ("No language-model API key is set, so I can't write a summary. "
                        "Here are the most relevant passages from the sources:")
            return ans

        # Generate
        system = PROMPTS[self.prompt_version].format(context=build_context(hits))
        t1 = time.time()
        try:
            raw = self.llm.chat(system, standalone, max_tokens=1000)
        except LLMError as e:
            ans.status, ans.reason = "error", str(e)
            ans.text = "I couldn't generate an answer. The most relevant passages are shown below."
            return ans
        ans.llm_ms, ans.model = int((time.time() - t1) * 1000), self.llm.label
        raw = re.sub(r"[【\[［]\s*(\d+)[^】\]］]*[】\]］]", r"[\1]", raw)   # some models write 【2】 or [2†source]

        # Gate 2: the model itself says the context is not enough.
        if REFUSAL_MARKER in raw:
            ans.status, ans.text = "declined", config.DECLINE_MESSAGE
            ans.reason = "The retrieved passages did not contain enough information (the model declined)."
            return ans

        ans.text = raw
        # Check 1: citations must point to real passages.
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", raw)}
        valid = {n for n in cited if 1 <= n <= len(ans.sources)}
        for s in ans.sources:
            s["cited"] = s["n"] in valid
        if not valid and self.prompt_version != "v1":
            ans.warnings.append("The answer did not cite any source passage - treat it with caution.")
        # Check 2: every figure in the answer should appear in the retrieved text.
        # the passage header (title, section, date) is part of what the model saw, so it counts too
        context_numbers = _numbers(" ".join(f"{c['title']} {c['section']} {c['date']} {c['text']}" for c, _ in hits))
        answer_numbers = _numbers(re.sub(r"\[\d+\]", "", raw))
        unverified = sorted(answer_numbers - context_numbers)
        if unverified:
            ans.warnings.append("These figures were not found in the retrieved sources: " + ", ".join(unverified))
        return ans

    @staticmethod
    def _src(n, c, score):
        return {"n": n, "title": c["title"], "section": c["section"], "url": c["url"], "date": c["date"],
                "source_type": c["source_type"], "doc_id": c["doc_id"], "score": round(score, 3),
                "text": c["text"], "cited": False}
