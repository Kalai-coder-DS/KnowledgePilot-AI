# Retrieval evaluation

No results yet. This file is replaced by the report from

```
python scripts/evaluate_retrieval.py
```

The script indexes the evaluation set in `eval/` (6 fictional documents, 60 questions
with known source pages) with the real embedding model and measures hit rate, MRR,
coverage of multi-source questions and the similarity threshold. No metric appears in
the app or README unless it comes from this report.
