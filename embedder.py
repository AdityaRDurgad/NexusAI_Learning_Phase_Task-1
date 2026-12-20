"""Step 2a - Embedding models behind one small interface."""
import numpy as np

import config


def chunk_embedding_text(chunk: dict) -> str:
    """Prepend the title so each chunk keeps its document context ("contextual chunk header")."""
    return f"{chunk['title']}\n{chunk['text']}"


class Embedder:
    def __init__(self, backend: str = None, model: str = None):
        self.backend = backend or config.EMBED_BACKEND
        self.model_name = model or config.EMBED_MODEL
        self._model = None
        self._tfidf = None
        
    # -- tfidf backend needs fitting on the corpus -------------------------------------------
    def fit(self, texts):
        if self.backend != "tfidf":
            return self
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                                      stop_words="english", min_df=1)
        X = self._tfidf.fit_transform(texts)
        return self

    def _prefixes(self):
        name = self.model_name.lower()
        if "e5" in name:
            return "query: ", "passage: "
        if "bge" in name:
            return "Represent this sentence for searching relevant passages: ", ""
        return "", ""

    def encode(self, texts, is_query: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if self.backend == "tfidf":
            V = self._tfidf.transform(texts).toarray()   # L2-normalised TF-IDF -> cosine = dot product
            return V.astype("float32")
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        q_pre, p_pre = self._prefixes()
        pre = q_pre if is_query else p_pre
        V = self._model.encode([pre + t for t in texts], normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
        return V.astype("float32")
