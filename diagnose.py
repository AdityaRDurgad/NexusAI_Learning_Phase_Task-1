import sys
from rag_pipeline import RAGPipeline

q = " ".join(sys.argv[1:])
pipe = RAGPipeline.from_disk_or_build()
for h in pipe.retriever.retrieve(q, k=8):
    c = h.chunk
    print(f"[{h.rank}] {c['chunk_id']:<12} cos={h.vector_score:.2f}  {c['text'][:110]!r}")