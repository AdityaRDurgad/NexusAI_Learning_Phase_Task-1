"""Step 2b - A searchable FAISS vector store (cosine similarity via normalised inner product)."""
import json
import pickle
from pathlib import Path

import faiss
import numpy as np

from ingest import load_chunks, save_chunks


class VectorStore:
    def __init__(self, index: faiss.Index):
        self.index = index

    @classmethod
    def build(cls, vectors: np.ndarray) -> "VectorStore":
        index = faiss.IndexFlatIP(vectors.shape[1])   # exact search; fine for a few hundred chunks
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
        return cls(index)

    @property
    def ntotal(self) -> int:
        return self.index.ntotal

    def search(self, qvec: np.ndarray, k: int):
        k = min(k, self.ntotal)
        scores, ids = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32"), k)
        return scores[0], ids[0]

    def vector(self, i: int) -> np.ndarray:
        return self.index.reconstruct(int(i))

    # -- persistence ---------------------------------------------------------------------------
    def save(self, directory: Path, chunks, embedder, settings: dict):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        save_chunks(chunks, directory / "chunks.jsonl")
        (directory / "settings.json").write_text(json.dumps(settings, indent=2))
        if embedder.backend == "tfidf":
            with open(directory / "embedder.pkl", "wb") as f:
                pickle.dump(embedder, f)

    @classmethod
    def load(cls, directory: Path):
        directory = Path(directory)
        index = faiss.read_index(str(directory / "faiss.index"))
        chunks = load_chunks(directory / "chunks.jsonl")
        settings = json.loads((directory / "settings.json").read_text())
        embedder = None
        if (directory / "embedder.pkl").exists():
            with open(directory / "embedder.pkl", "rb") as f:
                embedder = pickle.load(f)
        return cls(index), chunks, settings, embedder
