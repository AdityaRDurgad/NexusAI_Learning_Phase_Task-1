import sys, time
import pandas as pd
import config
from rag_pipeline import RAGPipeline

ids = sys.argv[1:] or ["Q12", "Q13", "Q21", "Q29"]
df = pd.read_csv(config.DATA_DIR / "benchmark_questions.csv")
pipe = RAGPipeline.from_disk_or_build()
for _, r in df[df.question_id.isin(ids)].iterrows():
    res = pipe.ask(r.question)
    print("=" * 90)
    print(r.question_id, r.question)
    print("ANSWER:   ", res.answer)
    print("CITED:    ", res.cited_doc_ids, "| EXPECTED:", r.expected_document_ids)
    print("REFERENCE:", r.reference_answer)
    time.sleep(4.5)