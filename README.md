# Evidence-Based AI Research Assistant — NexusAI Task 1

A document-based **Retrieval-Augmented Generation (RAG)** system over a 25-document Panama Papers / ICIJ Offshore Leaks corpus.
It retrieves evidence first, answers **only** from that evidence, cites its sources, shows the passages it used, and **abstains** when the documents do not contain the answer.

**Demo video:** <add link here>

```
Documents -> cleaning -> chunking -> embeddings -> FAISS + BM25 -> hybrid retrieval (RRF) -> [rerank]
          -> context expansion -> grounded prompt -> LLM -> citation validation -> answer + evidence
```

---

## 1. Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # add your key; on Windows: copy .env.example .env
streamlit run app.py        # web UI (first run builds the FAISS index)
python demo.py              # scripted terminal demo (good for a screen recording)
python evaluate.py --with-llm --split all     # full benchmark -> results/report.md, results/answers.csv
python rerun.py Q12 Q21     # re-run selected benchmark questions only
python diagnose.py "your question"            # show which chunks the retriever returns
```

`.env` example:

```
LLM_PROVIDER=gemini          # gemini | groq | openai | extractive (no key needed)
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash-lite
TOP_K=8
```

With `LLM_PROVIDER=extractive` the whole pipeline runs without any API key by quoting the best-matching sentences with citations.
The dataset is included in `data/NexusAI_Task1_Dataset/`. Never commit `.env` (it is in `.gitignore`).

---

## 2. Project structure

| File | Brief requirement | What it does |
|---|---|---|
| `ingest.py` | Ingestion and processing | Loads the `.txt` files, parses header fields, moves the trailing source-URL block into metadata (two formats occur in the corpus: `Source URLs:` and `Sources:`), normalises unicode/whitespace, and chunks with LangChain splitters. Every chunk keeps `doc_id, title, chunk_id, doc_type, reference_date, source_urls, start_index`. |
| `embedder.py`, `vectorstore.py` | Embeddings and vector store | Sentence-Transformers `all-MiniLM-L6-v2` (normalised vectors) in a FAISS `IndexFlatIP`, so inner product equals cosine similarity. The index, chunks and settings are persisted to `index/` and rebuilt automatically if settings change. |
| `retriever.py` | Retrieval | `vector`, `bm25` or `hybrid` (Reciprocal Rank Fusion) retrieval with configurable top-k and an optional cross-encoder reranker. |
| `generator.py` | Generation and attribution | Strict grounding prompt, numbered context blocks `[S1]...`, providers for Gemini / Groq / OpenAI / extractive, retry on rate limits and temporary server errors, handling of empty model replies, and citation validation. |
| `rag_pipeline.py` | — | Orchestrates the pipeline, the abstention gate and answer-time context expansion. |
| `app.py` | UI | Streamlit app: answer, evidence-strength badge, cited sources with links, retrieved passages with highlighting, full source-document viewer, live retrieval settings. |
| `evaluate.py` | Mini-research | Experiments on chunking, retrieval strategy, top-k and abstention threshold, plus an end-to-end benchmark run. Supports `--models`, `--rerank`, `--split dev|final|all`, `--k`. |
| `demo.py`, `rerun.py`, `diagnose.py` | — | Scripted demo, targeted re-runs of benchmark questions, and a retrieval debugger. |

---

## 3. Design decisions

### Chunking
`RecursiveCharacterTextSplitter` (paragraph, then sentence, then word), **600 characters with 100 overlap**, giving 60 chunks from 25 documents. The documents are short (about 1.3 KB), so very small chunks lose context and very large ones approach whole documents and make citations imprecise. A naive fixed-size splitter is included as a baseline for comparison.

### Contextual chunk header
The document title is prepended to each chunk **for embedding and BM25 only** (not for display), so a chunk such as "It reported at least $2 billion..." still knows which story it belongs to.

### Hybrid retrieval
Dense vectors handle paraphrases ("lenders" vs "banks"); BM25 catches exact names and figures ("Wintris", "11.5 million"). Reciprocal Rank Fusion merges the two rankings without needing to normalise incompatible score scales. Default top-k is **8**.

### Answer-time context expansion
After retrieval, the neighbouring chunks of the three best-matching documents (up to three extra chunks) are added to the context. This was introduced after failure analysis (section 5.4): a fact that sits in the next chunk of the same document, such as "what was **not** released" in `doc017_c01`, can score too low to be retrieved on its own. The abstention gate is applied **before** expansion, so it still judges the original retrieval.

### Three layers against hallucination
1. **Retrieval gate.** If the best cosine similarity of the retrieved chunks is below `MIN_SCORE` (0.30), the LLM is not called and the system abstains. This catches clearly off-topic questions.
2. **Prompt rules.** Answer only from the numbered passages; cite every claim as `[S#]`; reply `INSUFFICIENT_EVIDENCE:` when the passages do not contain the answer; reply `CLARIFY:` to ambiguous questions; never imply guilt; attribute allegations ("ICIJ reported...") and distinguish allegations, proceedings and final outcomes; keep dates and figures exactly; be complete but concise.
3. **Citation validation.** Citations to non-existent sources are stripped and flagged, answers without any citation are flagged as ungrounded, and the UI distinguishes **cited** passages from merely **retrieved** ones.

### Handling difficult cases
- **Insufficient evidence:** the system says what is missing and what the documents do cover (for example: Wintris "held claims connected to Icelandic banks", but no account number is given).
- **Ambiguity:** `CLARIFY:` responses are shown as a distinct state in the UI.
- **Time-bound facts:** the 2021 figure (more than $1.36 billion) and the 2025 figure (about $1.3 billion) are kept apart and dated in the answers.
- **Sensitive content:** answers about named individuals attribute claims to ICIJ and separate allegations from outcomes (for example, Panama's courts acquitted 28 people in a related case).
- **Reliability:** retries with backoff on rate limits (429) and temporary server errors (5xx), explicit handling of empty or blocked model replies, and an evaluation loop that records a failed question as an error instead of crashing.

---

## 4. Evaluation methodology

Benchmark: `benchmark_questions.csv` — **33 questions** (29 answerable, 4 unanswerable) covering direct, numerical, concept, case-study, method and cross-document questions.
Retrieval metrics are **document-level** over the answerable questions: **Hit@k** (any expected document retrieved), **Recall@k** (fraction of expected documents retrieved) and **MRR** (rank of the first expected document).
`--split dev` (Q01-Q18) was used for tuning and `--split final` (Q19-Q33) as a held-out check; the final numbers below use all 33.
End-to-end "correct behaviour" means: the answer cites at least one expected document, or the system abstains on an unanswerable question.

---

## 5. Results and findings

### 5.1 Chunking (vector retrieval, all 33 questions)

| Chunking | Size | Overlap | Chunks | Hit@5 | Recall@5 | MRR@5 | Hit@8 | Recall@8 | MRR@8 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| fixed | 600 | 0 | 50 | 0.966 | 0.816 | 0.816 | 1.000 | 0.908 | 0.822 |
| recursive | 300 | 50 | 122 | 0.931 | 0.764 | 0.783 | 1.000 | 0.828 | 0.800 |
| **recursive** | **600** | **100** | 60 | 0.966 | 0.799 | 0.796 | 0.966 | 0.891 | 0.796 |
| recursive | 600 | 0 | 60 | 0.966 | 0.799 | 0.796 | 0.966 | 0.891 | 0.796 |
| recursive | 1000 | 150 | 34 | 0.966 | 0.805 | 0.822 | 1.000 | 0.931 | 0.828 |

**Findings.**
- 300-character chunks were the weakest at k=5 (Recall 0.764): facts get separated from the context that makes them retrievable.
- 600 and 1000 characters perform similarly. With 29 answerable questions, one question moves a metric by about 0.03, so the differences between them are **within noise** and the retrieval metrics cannot pick a clear winner.
- Overlap made **no difference** (identical results with 0 and 100). The documents are short and the splitter breaks on paragraph boundaries first, so overlap is rarely exercised.
- I kept **recursive 600/100** because it never cuts mid-sentence and keeps citations precise; 1000-character chunks (34 chunks for 25 documents) are close to whole documents.

### 5.2 Retrieval strategy (all-MiniLM-L6-v2, all 33 questions)

| Strategy | Hit@5 | Recall@5 | MRR@5 | Hit@8 | Recall@8 | MRR@8 |
|:--|--:|--:|--:|--:|--:|--:|
| vector | 0.966 | 0.799 | 0.796 | 0.966 | 0.891 | 0.796 |
| bm25 | 0.966 | 0.874 | 0.891 | 1.000 | 0.943 | 0.897 |
| **hybrid** | 1.000 | 0.891 | 0.842 | 1.000 | 0.943 | 0.842 |

**Findings.**
- Hybrid is the only strategy with Hit@5 = 1.000, and it matches BM25's recall at k=8.
- BM25 has the best MRR and vector search is the weakest. The benchmark questions often reuse the documents' own wording ("11.5 million files", "Wintris"), which favours keyword matching.
- I chose **hybrid** because it combines exact-name matching with semantic matching and is safer when users paraphrase. This choice is argued from design, not proven by the benchmark (see limitations).

### 5.3 Top-k (hybrid, all 33 questions)

| k | Hit@k | Recall@k | MRR |
|--:|--:|--:|--:|
| 1 | 0.724 | 0.529 | 0.724 |
| 2 | 0.897 | 0.707 | 0.810 |
| 3 | 0.931 | 0.741 | 0.822 |
| 5 | 1.000 | 0.891 | 0.842 |
| 8 | 1.000 | 0.943 | 0.842 |

k=1 misses more than a quarter of the questions, and cross-document questions need several documents. Going from k=5 to k=8 raised recall from 0.891 to 0.943 with no MRR change and fixed several incomplete answers (section 5.4), so the default is **k=8**.

### 5.4 Failure analysis: correct but incomplete answers
A manual review of all 33 answers against the reference answers found no fabricated facts, but four answers were incomplete (Q12, Q13, Q21, Q29). Tracing them showed the cause was **retrieval, not generation**:

| Question | Problem | Cause | Fix | Result |
|:--|:--|:--|:--|:--|
| Q12 | Omitted that the firm contacted intermediaries to fill the gaps | Prompt favoured brevity | Prompt rule changed to "complete but concise" | Complete |
| Q13 | Omitted that offshore entities can be legitimate and what a record may reflect | Supporting chunk not in top-5 | k = 5 to 8 | Fixed |
| Q29 | Omitted role, dates and source investigation | Supporting chunk not in top-5 | k = 5 to 8 | Fixed |
| Q21 | Omitted that bank-account details, emails and transactions were not released | The sentence is in `doc017_c01`, which never reached the top 8 (confirmed with `diagnose.py`) | Neighbour-chunk expansion | Fixed |

After these changes all four abstention questions (Q15, Q16, Q30, Q31) still abstained, so the extra context did not make the model overconfident.

Claims I verified directly in the corpus (by searching the documents): the "810,000 entities in more than 200 countries and territories" figure belongs to the Offshore Leaks Database itself (doc012, doc015) and is distinct from the Panama Papers figure of 214,000 companies (doc002, doc016); the acquittal of 28 people in Panama comes from doc022; "did not publish raw documents or personal information en masse" is taken almost verbatim from doc017.

### 5.5 Abstention

| Threshold | Answerable kept (%) | Unanswerable abstained (%) |
|--:|--:|--:|
| 0.30 | 100.0 | 0.0 |
| 0.40 | 96.6 | 0.0 |
| 0.50 | 93.1 | 0.0 |
| 0.55 | 82.8 | 50.0 |
| 0.60 | 82.8 | 50.0 |

Mean best cosine similarity is **0.710** for answerable and **0.591** for unanswerable questions. The unanswerable questions are on-topic (for example, asking for a Wintris account number), so retrieval scores alone cannot separate them: even a threshold that catches half of them rejects 17% of valid questions. The retrieval gate is therefore only a cheap pre-filter for off-topic queries (kept at 0.30), and **prompt-level abstention does the real work**. End to end, the system abstained correctly on all four unanswerable questions.

### 5.6 End-to-end result (Gemini, all 33 questions)

**33 / 33 (100%)** showed correct behaviour: 29 answered questions cited at least one expected document and 4 unanswerable questions abstained. The same held for every question type (direct, numerical, concept, case study, method, cross-document, unanswerable).
This automatic check is deliberately lenient: it does not verify factual accuracy, and an answer passes if it cites **any** expected document. Factual accuracy was therefore checked by reading the answers against the reference answers (section 5.4).

---

## 6. Demo script

Streamlit (`streamlit run app.py`) or `python demo.py`. Show for each question: retrieved passages, answer, citations, evidence-strength badge.

1. **Direct fact:** "How many files were in the Panama Papers leak?"
2. **Different wording:** "Which lenders were reported to have set up the most shell firms?"
3. **Cross-document:** "What role did intermediaries play in the offshore company network?"
4. **Careful interpretation:** "Does being listed in the Offshore Leaks Database prove wrongdoing?"
5. **Insufficient evidence:** "What exact bank account number did Wintris use?"
6. **Off-topic (caught by the retrieval gate):** "Who won the 2022 FIFA World Cup?"

---

## 7. Limitations and future work

- **Small corpus and benchmark.** 25 short summaries, 29 answerable and only 4 unanswerable questions. One question shifts a metric by about 0.03, so small differences (chunk sizes, BM25 vs hybrid) are not statistically meaningful, and the abstention result is encouraging but not strong evidence.
- **Benchmark wording favours keyword search.** Many questions reuse the documents' wording, which likely explains BM25's lead. A set of paraphrased questions would test the semantic side of hybrid retrieval more fairly; this was not run.
- **Not evaluated.** The code supports cross-encoder reranking (`--rerank`) and comparing embedding models (`--models`), but these experiments were not run, so no results are reported for them. Retrieval metrics in sections 5.1-5.3 measure the raw retriever and do not include context expansion, which is applied at answer time.
- **Lenient automatic check.** Citation precision (extra, non-expected citations) was not measured; factual accuracy relied on manual review. Run-to-run variation of the LLM can change the wording and completeness of individual answers.
- **Evidence strength is a heuristic** based on cosine similarity, not a calibrated probability.
- **Time-bound facts.** The corpus contains figures from different dates (for example 2021 and 2025); answers state the reference date, but the corpus itself is a snapshot.
- **Free-tier API.** The evaluation spaces requests and retries on rate limits and temporary errors; results can vary slightly between runs.

Possible extensions: a paraphrased-question benchmark, reranking and embedding-model comparison, query rewriting for ambiguous questions, and a citation-precision metric.

---

## 8. Attribution

The corpus consists of summaries based on ICIJ reporting (Panama Papers and the Offshore Leaks Database) and an IMF country report. Source URLs are shown next to each cited passage in the UI. Offshore entities can have legitimate uses, and appearing in the data is not an accusation or proof of wrongdoing.