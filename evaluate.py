"""Mini-research: compare chunking, embeddings, retrieval strategies, reranking; test abstention.

Examples
  python evaluate.py                                   # chunk-size + retrieval-mode comparison
  python evaluate.py --models sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5
  python evaluate.py --rerank                          # adds hybrid+cross-encoder rerank
  python evaluate.py --with-llm --provider gemini      # end-to-end answers + citation / abstention checks
  python evaluate.py --split final                     # report on the held-out half (Q19-Q33)
"""
import argparse
import time
import numpy as np
import pandas as pd

import config
from embedder import Embedder
from ingest import load_documents
from rag_pipeline import RAGPipeline, build_index
from retriever import Retriever, evidence_strength


def load_questions(split="all"):
    df = pd.read_csv(config.DATA_DIR / "benchmark_questions.csv")
    df["qnum"] = df.question_id.str[1:].astype(int)
    if split == "dev":
        df = df[df.qnum <= 18]            # original questions: use for tuning
    elif split == "final":
        df = df[df.qnum > 18]             # added questions: held out for the final report
    df["expected"] = df.expected_document_ids.apply(lambda s: [] if s == "NONE" else s.split(";"))
    return df.reset_index(drop=True)


def doc_ranking(hits):
    seen, out = set(), []
    for h in hits:
        d = h.chunk["doc_id"]
        if d not in seen:
            seen.add(d); out.append(d)
    return out


def retrieval_metrics(retriever, qdf, k, mode, rerank):
    ans = qdf[qdf.expected.str.len() > 0]
    hit, rec, rr = [], [], []
    for _, row in ans.iterrows():
        docs = doc_ranking(retriever.retrieve(row.question, k=k, mode=mode, rerank=rerank))
        exp = set(row.expected)
        hit.append(float(bool(exp & set(docs))))
        rec.append(len(exp & set(docs)) / len(exp))
        rr.append(next((1 / (i + 1) for i, d in enumerate(docs) if d in exp), 0.0))
    return {"Hit@k": np.mean(hit), "Recall@k": np.mean(rec), "MRR": np.mean(rr)}


def top_scores(retriever, qdf, mode="vector"):
    out = []
    for _, row in qdf.iterrows():
        hits = retriever.retrieve(row.question, k=config.TOP_K, mode=mode, rerank=False)
        out.append(evidence_strength(hits)[1])
    return np.array(out)


def threshold_sweep(retriever, qdf):
    s = top_scores(retriever, qdf)
    unans = (qdf.expected.str.len() == 0).values
    rows = []
    for t in np.round(np.arange(0.10, 0.65, 0.05), 2):
        rows.append({"threshold": t,
                     "answerable_kept_%": 100 * np.mean(s[~unans] >= t),
                     "unanswerable_abstained_%": 100 * np.mean(s[unans] < t)})
    return pd.DataFrame(rows), s, unans


def md(df):
    return df.to_markdown(index=False, floatfmt=".3f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["all", "dev", "final"])
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--models", nargs="*", default=[config.EMBED_MODEL])
    ap.add_argument("--rerank", action="store_true", help="also evaluate cross-encoder reranking")
    ap.add_argument("--with-llm", action="store_true")
    ap.add_argument("--provider", default=config.LLM_PROVIDER)
    args = ap.parse_args()

    qdf = load_questions(args.split)
    docs = load_documents()
    n_ans = int((qdf.expected.str.len() > 0).sum())
    report = [f"# Evaluation report\n\nSplit: **{args.split}** ({len(qdf)} questions: {n_ans} answerable, "
              f"{len(qdf) - n_ans} unanswerable). Embedding backend: `{config.EMBED_BACKEND}`. k={args.k}. "
              f"Metrics are document-level over answerable questions.\n"]

    # ---- 1. chunking comparison (vector retrieval, first model) --------------------------------
    rows = []
    for strat, size, ov in [("fixed", 600, 0), ("recursive", 300, 50), ("recursive", 600, 100),
                            ("recursive", 600, 0), ("recursive", 1000, 150)]:
        chunks, store, emb = build_index(size, ov, strat, config.EMBED_BACKEND, args.models[0], docs)
        r = Retriever(chunks, store, emb, mode="vector", rerank=False)
        rows.append({"chunking": strat, "size": size, "overlap": ov, "chunks": len(chunks),
                     **retrieval_metrics(r, qdf, args.k, "vector", False)})
    chunk_df = pd.DataFrame(rows)
    report += ["## 1. Chunking (vector retrieval)\n", md(chunk_df), ""]

    # ---- 2. embedding models + retrieval strategies --------------------------------------------
    rows = []
    default_retriever = None
    for model in args.models:
        chunks, store, emb = build_index(model=model, docs=docs)
        r = Retriever(chunks, store, emb, rerank=False)
        if default_retriever is None:
            default_retriever = r
        modes = [("vector", False), ("bm25", False), ("hybrid", False)] + ([("hybrid", True)] if args.rerank else [])
        for mode, rr in modes:
            label = mode + ("+rerank" if rr else "")
            rows.append({"embedding": model.split("/")[-1], "retrieval": label,
                         **retrieval_metrics(r, qdf, args.k, mode, rr)})
    strat_df = pd.DataFrame(rows)
    report += ["## 2. Embedding model x retrieval strategy\n", md(strat_df), ""]

    # ---- 3. top-k sweep ------------------------------------------------------------------------
    rows = [{"k": k, "mode": "hybrid", **retrieval_metrics(default_retriever, qdf, k, "hybrid", False)}
            for k in (1, 2, 3, 5, 8)]
    topk_df = pd.DataFrame(rows)
    report += ["## 3. Top-k sweep (hybrid)\n", md(topk_df), ""]

    # ---- 4. abstention threshold sweep ---------------------------------------------------------
    sweep, s, unans = threshold_sweep(default_retriever, qdf)
    report += ["## 4. Abstention gate (best cosine score in top-k)\n",
               f"Mean top score - answerable: **{s[~unans].mean():.3f}**, unanswerable: **{s[unans].mean():.3f}**. "
               f"Pick the threshold that keeps almost all answerable questions while abstaining on unanswerable ones "
               f"(current `MIN_SCORE` = {config.MIN_SCORE}).\n", md(sweep), ""]

    # ---- 5. optional end-to-end ----------------------------------------------------------------
    if args.with_llm:
        pipe = RAGPipeline.from_disk_or_build(rebuild=True)
        rows = []
        for _, row in qdf.iterrows():
            exp = set(row.expected)
            try:
                res = pipe.ask(row.question, provider=args.provider)
                if exp:
                    ok = res.status == "answered" and bool(exp & set(res.cited_doc_ids))
                else:
                    ok = res.status == "abstained"
                status, cited, answer = res.status, ";".join(res.cited_doc_ids), res.answer
            except Exception as e:      # one failed question must not lose the whole run
                print(f"  {row.question_id} failed: {str(e)[:120]}")
                ok, status, cited, answer = False, "error", "", f"ERROR: {str(e)[:200]}"
            rows.append({"id": row.question_id, "type": row.question_type, "status": status,
                         "correct_behaviour": ok, "cited_docs": cited,
                         "expected_docs": row.expected_document_ids, "answer": answer,
                         "reference": row.reference_answer})
            pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "answers_partial.csv", index=False)
            print(f"  {row.question_id}: {status}")
            time.sleep(4.5)
        e2e = pd.DataFrame(rows)
        e2e.to_csv(config.RESULTS_DIR / "answers.csv", index=False)
        summ = e2e.groupby("type").correct_behaviour.mean().mul(100).round(1).reset_index()
        report += [f"## 5. End-to-end ({args.provider})\n",
                   f"Overall correct behaviour (answered + cites an expected doc, or abstained on unanswerable): "
                   f"**{100 * e2e.correct_behaviour.mean():.1f}%**. Full answers in `results/answers.csv` - "
                   f"read them against the reference answers; this automatic check does not verify factual accuracy.\n",
                   md(summ), ""]

    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "report.md").write_text("\n".join(report), encoding="utf-8")
    chunk_df.to_csv(config.RESULTS_DIR / "chunking.csv", index=False)
    strat_df.to_csv(config.RESULTS_DIR / "strategies.csv", index=False)
    print("\n".join(report))


if __name__ == "__main__":
    main()
