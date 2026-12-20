"""Scripted demo of the full pipeline - good for a screen recording.
   python demo.py [--provider extractive|gemini|groq|openai]"""
import argparse
import textwrap

from rag_pipeline import RAGPipeline

DEMO = [
    ("Direct fact",            "How many files were in the Panama Papers leak?"),
    ("Different wording",      "Which lenders were reported to have set up the most shell firms?"),
    ("Cross-document",         "What role did intermediaries play in the offshore company network?"),
    ("Careful interpretation", "Does being listed in the Offshore Leaks Database prove wrongdoing?"),
    ("INSUFFICIENT EVIDENCE",  "What exact bank account number did Wintris use?"),
    ("Out of domain",          "Who won the 2022 FIFA World Cup?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None)
    args = ap.parse_args()
    pipe = RAGPipeline.from_disk_or_build(rebuild=True)
    for label, q in DEMO:
        r = pipe.ask(q, provider=args.provider)
        print("=" * 100)
        print(f"[{label}]  Q: {q}")
        print(f"status={r.status}  evidence={r.strength} (top cosine {r.top_score:.2f})  gated={r.gated}")
        print("-" * 100)
        print("ANSWER:\n" + textwrap.fill(r.answer, 100))
        print("\nRETRIEVED EVIDENCE:")
        for h in r.hits:
            c = h.chunk
            mark = "*" if h.rank in r.cited else " "
            print(f" {mark}[S{h.rank}] {c['chunk_id']:<12} cos={h.vector_score:.2f} bm25={h.bm25_score:.1f} | {c['title']}")
        for w in r.warnings:
            print("WARNING:", w)


if __name__ == "__main__":
    main()
