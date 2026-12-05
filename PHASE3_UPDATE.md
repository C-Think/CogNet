# CogNet Phase 3 — Evidence-Aware Cognitive Graph & Causal Reliability

## Changes

1. Curriculum evidence now requires explicit curriculum-context markers, a course-specific anchor in the same passage, and excludes passages containing contact/profile/navigation noise (email addresses, LinkedIn URLs, CV/profile markers, and generic URLs).
2. Topic labels still must appear verbatim in the original source passage. Graph entity matching alone cannot establish topic evidence.
3. Every topic now carries `evidence_confidence`: 1.0 for GraphRAG-grounded, 0.8 for curriculum-grounded source passages, and 0.0 for inferred placeholders.
4. Cognitive topic relevance scores are weighted by evidence confidence. Inferred placeholders therefore cannot gain relevance from graph attention simply because the learner profile aligns with their default affinities.
5. R-Score values below 0.05 are explicitly flagged as very low. The master explanation now warns that CATE/ITE values are exploratory and not decision-grade causal estimates when model fit is weak.
6. The PDF report now uses the actual dataset mean for `C_vis` rather than the former hard-coded `0.50 (approx)` value. This addresses the inconsistent mean reported in Student 14.
7. Numeric Prompt Guard probability parsing from the previous ScoreFix release is retained.

## Important interpretation

The stricter course-specific passage check is intentionally conservative. It may result in more inferred placeholders if a retrieved passage does not explicitly connect the topic to the course. That is preferable to falsely labelling unrelated graduate-profile or programme content as verified curriculum evidence. If a university's syllabus format places the course heading and topic list on separate pages, retrieval should be improved to carry verified course-section context across those pages rather than weakening the evidence rule.

## Validation

Run:

```bash
python -m py_compile app.py cognet_graphrag.py
python test_prompt_guard_scores.py
python test_phase3_evidence_reliability.py
```

These are source-level regression checks. Live OpenAI/Groq calls, university-site retrieval, GraphRAG indexing, and Streamlit deployment must still be verified in the deployed environment.
