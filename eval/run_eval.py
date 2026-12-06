"""Evaluation harness.   Run from the project folder:

  python -m eval.run_eval                  retrieval-only metrics (no API key needed)
  python -m eval.run_eval --scores         + score distribution and the best decline threshold
  python -m eval.run_eval --ablate         compare chunk sizes / overlaps / top-k
  python -m eval.run_eval --llm --prompt v1|v2|final   full pipeline with the language model
                                           (add --sleep 4 on free API tiers)

Every run writes eval/results/<mode>_<timestamp>.csv + .md so numbers in your slides are REAL.
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

from rag import config
from rag.embeddings import get_embedder
from rag.ingest import build_chunks
from rag.llm import LLMClient
from rag.pipeline import RAGPipeline, build_store

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def load_tests():
    return json.loads((HERE / "test_set.json").read_text(encoding="utf-8"))


def first_rank(hits, expected):
    for i, (c, _s) in enumerate(hits, start=1):
        if c["doc_id"] in expected:
            return i
    return None


def pct(n, d):
    return f"{(100 * n / d):.0f}%" if d else "n/a"


# ----------------------------------------------------------------------------- retrieval
def retrieval_rows(pipe, tests, k):
    rows = []
    for t in tests:
        hits = pipe.retrieve(t["question"], k)
        top = hits[0][1] if hits else 0.0
        rank = first_rank(hits, t["expected_docs"]) if t["expected_docs"] else None
        rows.append({**t, "top_score": round(top, 3), "rank": rank,
                     "top_doc": hits[0][0]["doc_id"] if hits else "", "top_section": hits[0][0]["section"] if hits else ""})
    return rows


def retrieval_summary(rows, threshold):
    ins = [r for r in rows if r["category"] in ("in_scope", "conflict", "paraphrase")]
    oos = [r for r in rows if r["category"] == "out_of_scope"]
    hit = sum(1 for r in ins if r["rank"])
    hit1 = sum(1 for r in ins if r["rank"] == 1)
    mrr = sum((1 / r["rank"]) for r in ins if r["rank"]) / len(ins) if ins else 0
    kept = sum(1 for r in ins if r["top_score"] >= threshold)
    rejected = sum(1 for r in oos if r["top_score"] < threshold)
    return {"n_in_scope": len(ins), "hit_at_k": hit, "hit_at_1": hit1, "mrr": round(mrr, 3),
            "in_scope_kept_by_threshold": kept, "n_oos": len(oos), "oos_rejected_by_threshold": rejected}


def best_threshold(rows):
    ins = [r["top_score"] for r in rows if r["category"] in ("in_scope", "conflict", "paraphrase")]
    oos = [r["top_score"] for r in rows if r["category"] == "out_of_scope"]
    best = (0, 0.0)
    for i in range(0, 90):
        th = i / 100
        bal = (sum(s >= th for s in ins) / len(ins) + sum(s < th for s in oos) / len(oos)) / 2
        if bal > best[0] + 1e-9:
            best = (bal, th)
    return best[1], best[0]


# ----------------------------------------------------------------------------- full pipeline
def llm_rows(pipe, tests, sleep, progress=None):
    rows = []
    for t in tests:
        a = pipe.ask(t["question"])
        rank = first_rank([(s, 0) for s in [{"doc_id": x["doc_id"]} for x in a.sources]], t["expected_docs"]) if t["expected_docs"] else None
        text = a.text if a.status == "answered" else ""
        correct = None
        if t["category"] in ("in_scope", "conflict", "paraphrase"):
            correct = a.status == "answered" and all(re.search(p, text, re.I) for p in t["must_include"])
        cited = any(s["cited"] for s in a.sources)
        grounded = (a.status == "answered") and cited and not any("not found in the retrieved" in w for w in a.warnings)
        rows.append({**t, "status": a.status, "top_score": round(a.top_score, 3), "rank": rank, "correct": correct,
                     "grounded": grounded if a.status == "answered" else None, "reason": a.reason,
                     "warnings": " | ".join(a.warnings), "answer": a.text.replace("\n", " ")[:600]})
        line = f"  {t['id']} {a.status:<14} score={a.top_score:.2f} {'OK ' if correct else ('BAD' if correct is False else '   ')} {t['question'][:60]}"
        if progress:
            progress(len(rows), len(tests), line)
        else:
            print(line)
        time.sleep(sleep)
    return rows


def llm_summary(rows):
    ins = [r for r in rows if r["category"] in ("in_scope", "conflict", "paraphrase")]
    oos = [r for r in rows if r["category"] == "out_of_scope"]
    ans = [r for r in rows if r["status"] == "answered"]
    return {
        "answer_correct": f"{sum(1 for r in ins if r['correct'])}/{len(ins)}",
        "false_refusals": f"{sum(1 for r in ins if r['status'] == 'declined')}/{len(ins)}",
        "oos_declined": f"{sum(1 for r in oos if r['status'] == 'declined')}/{len(oos)}",
        "oos_wrongly_answered": [r["id"] for r in oos if r["status"] != "declined"],
        "answered_and_grounded": f"{sum(1 for r in ans if r['grounded'])}/{len(ans)}",
        "errors": sum(1 for r in rows if r["status"] == "error"),
    }


# ----------------------------------------------------------------------------- retrieval-mode comparison
def mode_comparison(pipe, tests, k):
    """Dense vs sparse vs hybrid on the same chunks: hit@1, hit@k, MRR on answerable questions."""
    ins = [t for t in tests if t["category"] in ("in_scope", "conflict", "paraphrase")]
    out = []
    for mode in ("dense", "sparse", "hybrid"):
        h1 = hk = 0
        mrr = 0.0
        for t in ins:
            r = first_rank(pipe.retrieve(t["question"], k, mode=mode), t["expected_docs"])
            if r:
                hk += 1
                h1 += r == 1
                mrr += 1 / r
        out.append({"mode": mode, "hit@1": f"{h1}/{len(ins)}", f"hit@{k}": f"{hk}/{len(ins)}", "MRR": round(mrr / len(ins), 3)})
    return out


# ----------------------------------------------------------------------------- ablation
def _encode_light(embedder, texts, cache, batch=8):
    """Embed in small batches and reuse vectors already computed, so memory stays low on the free tier."""
    import gc
    import numpy as np
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    if getattr(embedder, "vec", None) is not None:           # TF-IDF fallback is cheap and needs fit()
        return embedder.encode(texts)
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        for t, v in zip(part, embedder.encode(part)):
            cache[t] = v
    gc.collect()
    return np.array([cache[t] for t in texts], dtype="float32")


def ablate(tests, embedder=None, verbose=True, progress=None):
    import gc
    from rag.vectorstore import VectorStore
    embedder = embedder or get_embedder()
    ins = [t for t in tests if t["category"] in ("in_scope", "conflict", "paraphrase")]
    if verbose:
        print(f"\nAblation on {len(ins)} in-scope questions | embedder: {embedder.name}\n")
        print(f"{'chunk':>6} {'overlap':>8} {'chunks':>7} | " + " ".join(f"hit@{k}".rjust(7) for k in (1, 2, 4, 6)) + "  MRR@6")
    out, cache = [], {}
    qvecs = embedder.encode([t["question"] for t in ins]) if getattr(embedder, "vec", None) is None else None
    combos = [(s, o) for s in (400, 800, 1200) for o in (0, 150)]
    for n, (size, ov) in enumerate(combos, 1):
        if progress:
            progress(n, len(combos), f"chunk {size} / overlap {ov}")
        chunks = build_chunks(size, ov)
        texts = [c["embed_text"] for c in chunks]
        if getattr(embedder, "vec", None) is not None:
            embedder.fit(texts)
        store = VectorStore(_encode_light(embedder, texts, cache), chunks)
        res = {k: 0 for k in (1, 2, 4, 6)}
        mrr = 0
        for i, t in enumerate(ins):
            qv = qvecs[i] if qvecs is not None else embedder.encode([t["question"]])[0]
            hits = store.search(qv, 6)
            r = first_rank(hits, t["expected_docs"])
            if r:
                mrr += 1 / r
                for k in res:
                    res[k] += r <= k
        line = f"{size:>6} {ov:>8} {len(chunks):>7} | " + " ".join(pct(res[k], len(ins)).rjust(7) for k in (1, 2, 4, 6)) + f"  {mrr / len(ins):.3f}"
        if verbose:
            print(line)
        out.append({"chunk_size": size, "overlap": ov, "chunks": len(chunks), **{f"hit@{k}": pct(res[k], len(ins)) for k in (1, 2, 4, 6)}, "MRR@6": round(mrr / len(ins), 3), "_line": line})
        del store, chunks, texts
        gc.collect()
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--prompt", default=config.PROMPT_VERSION, choices=["v1", "v2", "final"])
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0)
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tests = load_tests()

    if a.ablate:
        rows = ablate(tests)
        (RESULTS / f"ablation_{stamp}.md").write_text("```\n" + "\n".join(r["_line"] for r in rows) + "\n```\n", encoding="utf-8")
        return

    llm = None
    if a.llm:
        llm = LLMClient.from_env()
        if llm is None:
            raise SystemExit("No API key found. Set GEMINI_API_KEY (or GROQ_API_KEY) in .env first.")
    # Same three configurations as the web version's Evaluation tab:
    #   v1 = naive prompt, no gates | v2 = v2 prompt + score gate | final = final prompt + score gate + query gate
    gates = {"v1": dict(min_score=-1.0, query_gate=False), "v2": dict(query_gate=False), "final": dict(query_gate=True)}
    pipe = RAGPipeline.load_or_build(llm=llm, top_k=a.top_k, prompt_version=a.prompt, **(gates[a.prompt] if a.llm else {}))
    for r in mode_comparison(pipe, tests, a.top_k):
        print("  mode", r)
    print(f"Embedder: {pipe.meta['embedder']} | chunks: {pipe.meta['n_chunks']} | threshold: {pipe.min_score} | top_k: {pipe.top_k}")

    rows = retrieval_rows(pipe, tests, a.top_k)
    rs = retrieval_summary(rows, pipe.min_score)
    print("\n== RETRIEVAL ==")
    print(f"Hit@{a.top_k}: {rs['hit_at_k']}/{rs['n_in_scope']} ({pct(rs['hit_at_k'], rs['n_in_scope'])}) | "
          f"Hit@1: {rs['hit_at_1']}/{rs['n_in_scope']} | MRR: {rs['mrr']}")
    print(f"Threshold {pipe.min_score}: keeps {rs['in_scope_kept_by_threshold']}/{rs['n_in_scope']} in-scope, "
          f"rejects {rs['oos_rejected_by_threshold']}/{rs['n_oos']} out-of-scope")
    for cat in ("in_scope", "conflict", "paraphrase"):
        sub = [r for r in rows if r["category"] == cat]
        if sub:
            print(f"  {cat:<11} hit@{a.top_k} {sum(1 for r in sub if r['rank'])}/{len(sub)} | hit@1 {sum(1 for r in sub if r['rank'] == 1)}/{len(sub)}")
    misses = [r for r in rows if r["category"] in ("in_scope", "conflict", "paraphrase") and not r["rank"]]
    for r in misses:
        print(f"  MISS {r['id']}: '{r['question']}' -> top doc {r['top_doc']} ({r['top_section']}) score {r['top_score']}")

    if a.scores:
        ins = sorted(r["top_score"] for r in rows if r["category"] in ("in_scope", "conflict", "paraphrase"))
        oos = sorted(r["top_score"] for r in rows if r["category"] == "out_of_scope")
        th, bal = best_threshold(rows)
        print("\n== SCORE DISTRIBUTION (best-chunk cosine) ==")
        print("in-scope     min/median/max:", ins[0], ins[len(ins) // 2], ins[-1])
        print("out-of-scope min/median/max:", oos[0], oos[len(oos) // 2], oos[-1])
        print(f"Best single threshold on this test set: {th:.2f} (balanced accuracy {bal:.2f}). "
              f"Set MIN_SCORE={th:.2f} to use it. NOTE: tune on one split, report on another if you can.")
        print("Out-of-scope questions sorted by score (these are the ones the threshold must reject):")
        for r in sorted((r for r in rows if r["category"] == "out_of_scope"), key=lambda r: -r["top_score"]):
            print(f"  {r['top_score']:.3f} {r['id']} {r['question']}")

    fieldnames = None
    if a.llm:
        print(f"\n== FULL PIPELINE (prompt={a.prompt}, model={llm.label}) ==")
        rows = llm_rows(pipe, tests, a.sleep)
        ls = llm_summary(rows)
        print("\n" + json.dumps(ls, indent=2))
        mode = f"llm_{a.prompt}"
        summary = {"retrieval": rs, "llm": ls}
    else:
        mode = "retrieval"
        summary = {"retrieval": rs}

    csv_path = RESULTS / f"{mode}_{stamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [k for k in rows[0].keys() if k not in ("expected_docs", "must_include")]
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md = [f"# Evaluation run {stamp} ({mode})", f"- embedder: {pipe.meta['embedder']}",
          f"- chunk size/overlap: {pipe.meta['chunk_size']}/{pipe.meta['overlap']}, top_k {a.top_k}, threshold {pipe.min_score}",
          "```json", json.dumps(summary, indent=2), "```"]
    (RESULTS / f"{mode}_{stamp}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved {csv_path.name} and .md in eval/results/")


if __name__ == "__main__":
    main()
