"""Step 3 - Retrieval: vector (FAISS), keyword (BM25), hybrid (Reciprocal Rank Fusion), optional rerank."""
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

import config
from embedder import chunk_embedding_text

STOP = set("""a an the and or of to in on for with by at from is are was were be been being as that this these those
it its what which who whom how why when where did do does done has have had not no than then so such into about
over after before between their there they them he she his her we you i can could should would may might will""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOP and len(t) > 1]


@dataclass
class Hit:
    rank: int
    chunk: dict
    vector_score: float          # cosine similarity query<->chunk (always filled)
    bm25_score: float
    fused_score: float           # score used for ordering before rerank
    rerank_score: Optional[float] = None


class Retriever:
    def __init__(self, chunks, store, embedder, mode=None, rerank=None):
        self.chunks, self.store, self.embedder = chunks, store, embedder
        self.mode = mode or config.RETRIEVAL_MODE
        self.use_rerank = config.USE_RERANK if rerank is None else rerank
        self.bm25 = BM25Okapi([tokenize(chunk_embedding_text(c)) for c in chunks])
        self._ce = None

    def _cross_encoder(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(config.RERANK_MODEL)
        return self._ce

    def retrieve(self, query: str, k: int = None, mode: str = None, rerank: bool = None,
                 fetch_k: int = None) -> list[Hit]:
        k = k or config.TOP_K
        mode = mode or self.mode
        rerank = self.use_rerank if rerank is None else rerank
        n = len(self.chunks)
        fetch_k = min(max(fetch_k or config.FETCH_K, k), n)

        qv = self.embedder.encode([query], is_query=True)[0]
        v_scores, v_ids = self.store.search(qv, fetch_k)
        vec_score = {int(i): float(s) for i, s in zip(v_ids, v_scores)}
        vec_rank = {int(i): r for r, i in enumerate(v_ids)}

        bm = self.bm25.get_scores(tokenize(query))
        bm_ids = [int(i) for i in np.argsort(-bm)[:fetch_k]]
        bm_rank = {i: r for r, i in enumerate(bm_ids)}

        if mode == "vector":
            fused = {i: vec_score[i] for i in vec_score}
        elif mode == "bm25":
            fused = {i: float(bm[i]) for i in bm_ids}
        else:  # hybrid: Reciprocal Rank Fusion of the two rankings
            fused = {}
            for ranks in (vec_rank, bm_rank):
                for i, r in ranks.items():
                    fused[i] = fused.get(i, 0.0) + 1.0 / (config.RRF_K + r + 1)

        order = sorted(fused, key=fused.get, reverse=True)[:fetch_k]
        hits = []
        for i in order:
            if i not in vec_score:      # found only by BM25 -> still compute its cosine score
                vec_score[i] = float(np.dot(qv, self.store.vector(i)))
            hits.append(Hit(0, self.chunks[i], vec_score[i], float(bm[i]), fused[i]))

        if rerank and hits:
            ce = self._cross_encoder()
            scores = ce.predict([(query, chunk_embedding_text(h.chunk)) for h in hits])
            for h, s in zip(hits, scores):
                h.rerank_score = float(s)
            hits.sort(key=lambda h: h.rerank_score, reverse=True)

        hits = hits[:k]
        for r, h in enumerate(hits, 1):
            h.rank = r
        return hits


def evidence_strength(hits: list[Hit]) -> tuple[str, float]:
    """Coarse confidence indicator from the best cosine similarity among retrieved chunks."""
    top = max((h.vector_score for h in hits), default=0.0)
    lo = config.MIN_SCORE
    if top < lo:
        return "insufficient", top
    if top < lo + 0.20:
        return "moderate", top
    return "strong", top
