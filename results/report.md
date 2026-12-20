# Evaluation report

Split: **all** (33 questions: 29 answerable, 4 unanswerable). Embedding backend: `sbert`. k=5. Metrics are document-level over answerable questions.

## 1. Chunking (vector retrieval)

| chunking   |   size |   overlap |   chunks |   Hit@k |   Recall@k |   MRR |
|:-----------|-------:|----------:|---------:|--------:|-----------:|------:|
| fixed      |    600 |         0 |       50 |   0.966 |      0.816 | 0.816 |
| recursive  |    300 |        50 |      122 |   0.931 |      0.764 | 0.783 |
| recursive  |    600 |       100 |       60 |   0.966 |      0.799 | 0.796 |
| recursive  |    600 |         0 |       60 |   0.966 |      0.799 | 0.796 |
| recursive  |   1000 |       150 |       34 |   0.966 |      0.805 | 0.822 |

## 2. Embedding model x retrieval strategy

| embedding        | retrieval   |   Hit@k |   Recall@k |   MRR |
|:-----------------|:------------|--------:|-----------:|------:|
| all-MiniLM-L6-v2 | vector      |   0.966 |      0.799 | 0.796 |
| all-MiniLM-L6-v2 | bm25        |   0.966 |      0.874 | 0.891 |
| all-MiniLM-L6-v2 | hybrid      |   1.000 |      0.891 | 0.842 |

## 3. Top-k sweep (hybrid)

|   k | mode   |   Hit@k |   Recall@k |   MRR |
|----:|:-------|--------:|-----------:|------:|
|   1 | hybrid |   0.724 |      0.529 | 0.724 |
|   2 | hybrid |   0.897 |      0.707 | 0.810 |
|   3 | hybrid |   0.931 |      0.741 | 0.822 |
|   5 | hybrid |   1.000 |      0.891 | 0.842 |
|   8 | hybrid |   1.000 |      0.943 | 0.842 |

## 4. Abstention gate (best cosine score in top-k)

Mean top score - answerable: **0.710**, unanswerable: **0.591**. Pick the threshold that keeps almost all answerable questions while abstaining on unanswerable ones (current `MIN_SCORE` = 0.3).

|   threshold |   answerable_kept_% |   unanswerable_abstained_% |
|------------:|--------------------:|---------------------------:|
|       0.100 |             100.000 |                      0.000 |
|       0.150 |             100.000 |                      0.000 |
|       0.200 |             100.000 |                      0.000 |
|       0.250 |             100.000 |                      0.000 |
|       0.300 |             100.000 |                      0.000 |
|       0.350 |             100.000 |                      0.000 |
|       0.400 |              96.552 |                      0.000 |
|       0.450 |              93.103 |                      0.000 |
|       0.500 |              93.103 |                      0.000 |
|       0.550 |              82.759 |                     50.000 |
|       0.600 |              82.759 |                     50.000 |
