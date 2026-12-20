"""Central configuration. Everything can be overridden with environment variables / .env"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data" / "NexusAI_Task1_Dataset"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "index"))
RESULTS_DIR = ROOT / "results"

# ---- chunking -------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 600))       # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "recursive")  # recursive | fixed

# ---- embeddings -----------------------------------------------------------
# "sbert"  -> Sentence Transformers (default, what the brief asks for)
# "tfidf"  -> offline TF-IDF (lexical) fallback (no model download; used for testing)
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "sbert")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---- retrieval ------------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", 5))
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")   # vector | bm25 | hybrid
USE_RERANK = os.getenv("USE_RERANK", "0") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
FETCH_K = int(os.getenv("FETCH_K", 20))                  # candidates before fusion / rerank
RRF_K = 60

# Abstention gate: if the best cosine similarity of the retrieved chunks is below this,
# the question is treated as "not covered" and the LLM is not even called.
# Tune with `python evaluate.py` (threshold sweep). MiniLM cosine scores of ~0.25-0.35 are a sane start.
_DEFAULT_MIN = {"sbert": 0.30, "tfidf": 0.12}
MIN_SCORE = float(os.getenv("MIN_SCORE", _DEFAULT_MIN.get(EMBED_BACKEND, 0.30)))

# ---- LLM ------------------------------------------------------------------
# gemini | groq | openai | extractive (no API key needed; quotes best sentences)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
