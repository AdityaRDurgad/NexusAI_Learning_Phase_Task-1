"""Wires everything together: Document -> Chunks -> Embeddings -> Retrieval -> Context -> LLM -> Grounded answer."""
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config
from embedder import Embedder, chunk_embedding_text
from generator import generate, postprocess
from ingest import chunk_documents, load_documents
from retriever import Hit, Retriever, evidence_strength
from vectorstore import VectorStore

ABSTAIN_MSG = ("I can't answer this from the provided documents. The closest passages retrieved "
               "(shown below) don't address the question, so I won't guess.")


def build_index(chunk_size=None, overlap=None, strategy=None, backend=None, model=None, docs=None):
    """Build chunks + embeddings + FAISS index in memory. Returns (chunks, store, embedder)."""
    docs = docs or load_documents()
    chunks = chunk_documents(docs, chunk_size, overlap, strategy)
    embedder = Embedder(backend, model)
    texts = [chunk_embedding_text(c) for c in chunks]
    embedder.fit(texts)
    store = VectorStore.build(embedder.encode(texts))
    return chunks, store, embedder


def _settings():
    return {"chunk_size": config.CHUNK_SIZE, "overlap": config.CHUNK_OVERLAP, "strategy": config.CHUNK_STRATEGY,
            "backend": config.EMBED_BACKEND, "model": config.EMBED_MODEL}


@dataclass
class RAGResult:
    query: str
    answer: str
    status: str                      # answered | abstained | clarify | error
    hits: list
    cited: list = field(default_factory=list)       # source numbers (1-based) the answer cites
    strength: str = ""
    top_score: float = 0.0
    warnings: list = field(default_factory=list)
    gated: bool = False              # True if abstained by the score gate (no LLM call)
    seconds: float = 0.0

    @property
    def cited_doc_ids(self):
        return sorted({self.hits[i - 1].chunk["doc_id"] for i in self.cited})


class RAGPipeline:
    def __init__(self, chunks, store, embedder, mode=None, rerank=None):
        self.retriever = Retriever(chunks, store, embedder, mode, rerank)

    @classmethod
    def from_disk_or_build(cls, rebuild=False, **kw):
        index_dir = Path(config.INDEX_DIR)
        if not rebuild and (index_dir / "faiss.index").exists():
            store, chunks, settings, embedder = VectorStore.load(index_dir)
            if settings == _settings():
                embedder = embedder or Embedder()
                return cls(chunks, store, embedder, **kw)
        chunks, store, embedder = build_index()
        store.save(index_dir, chunks, embedder, _settings())
        return cls(chunks, store, embedder, **kw)

    def _expand(self, query, hits, extra_n=3):
        """Add neighbouring chunks of the top-3 hits so facts split across a chunk boundary stay together."""
        r = self.retriever
        idx = {c["chunk_id"]: i for i, c in enumerate(r.chunks)}
        have = {h.chunk["chunk_id"] for h in hits}
        qv = r.embedder.encode([query], is_query=True)[0]
        extra = []
        for h in hits[:3]:
            doc, n = h.chunk["chunk_id"].rsplit("_c", 1)
            for j in (int(n) + 1, int(n) - 1):
                cid = f"{doc}_c{j:02d}"
                if cid in idx and cid not in have and len(extra) < extra_n:
                    i = idx[cid]
                    extra.append(Hit(0, r.chunks[i], float(np.dot(qv, r.store.vector(i))), 0.0, 0.0))
                    have.add(cid)
        hits = hits + extra
        for rank, h in enumerate(hits, 1):
            h.rank = rank
        return hits

    def ask(self, query, k=None, mode=None, rerank=None, provider=None, min_score=None) -> RAGResult:
        t0 = time.time()
        min_score = config.MIN_SCORE if min_score is None else min_score
        hits = self.retriever.retrieve(query, k=k, mode=mode, rerank=rerank)
        strength, top = evidence_strength(hits)
        if top < min_score:            # retrieval gate: nothing relevant enough -> abstain
            return RAGResult(query, ABSTAIN_MSG, "abstained", hits, [], "insufficient", top,
                             gated=True, seconds=time.time() - t0)
        hits = self._expand(query, hits)   # after the gate, so the gate judges the original retrieval
        raw = generate(query, hits, provider)
        pp = postprocess(raw, len(hits))
        return RAGResult(query, pp["text"], pp["status"], hits, pp["cited"], strength, top,
                         pp["warnings"], seconds=time.time() - t0)


if __name__ == "__main__":
    import sys
    pipe = RAGPipeline.from_disk_or_build(rebuild=True)
    q = " ".join(sys.argv[1:]) or "How many files were in the Panama Papers leak?"
    r = pipe.ask(q)
    print(r.answer, "\n", r.status, r.cited_doc_ids)