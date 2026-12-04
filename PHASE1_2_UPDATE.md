# CogNet Advisor — Phase 1 & 2 Update

This package is based on the uploaded `app (3).py` and retains the existing FSLSM assessment, comparative causal analysis, Microsoft GraphRAG integration, NetworkX cognitive graphs, learning-resource recommendations, cross-validation and seven-page PDF report.

## Changes in this revision

### Phase 1 — Topic evidence diagnostics
- LLM topic-extraction failures are now recorded in the reasoning trace rather than silently converted into an empty candidate list.
- Missing curriculum passages and missing LLM configuration are reported explicitly.
- Topic-validation warnings are copied into the per-course reasoning trace.
- The strict source-grounding policy remains: a topic is not called verified unless the original curriculum passage supports it. Inferred placeholders remain visibly inferred.
- Corrected the invalid default model label `gpt-6-luna` to `gpt-4.1-mini` and removed the silent fallback to `gpt-3.5-turbo`. Configure a model actually available to the API account; model failures are now explicit.

### Phase 2 — University curriculum retrieval
- Added an optional official university website URL field.
- The supplied URL is treated as a Tier 1 starting point, which helps when search-provider credits are exhausted.
- CogNet discovers a bounded number of same-domain links with curriculum-related labels, including course outlines, syllabi and PDFs.
- Each linked document is independently checked for course relevance and curriculum signals before acceptance.
- The internal crawl is bounded to avoid unbounded crawling and cross-domain drift.

## Streamlit Secrets

```toml
OPENAI_API_KEY = "your-openai-key"
OPENAI_MODEL = "gpt-4.1-mini"
SERPAPI_API_KEY = "your-serpapi-key"
GRAPHRAG_MODEL = "gpt-4.1-mini"
GRAPHRAG_EMBEDDING_MODEL = "text-embedding-3-small"
```

The official university URL field can be used without SerpApi, but it cannot discover an unknown university URL by itself. Groq is an LLM provider, not a web-search provider. GraphRAG's generation and embedding credentials remain separate from the application chat-model configuration.

## Deploy

1. Replace the deployed `app.py` with this package's `app.py`.
2. Keep `cognet_graphrag.py`, `requirements.txt`, tests and setup files in the same project directory.
3. Configure Streamlit Secrets.
4. Deploy and enter the university name plus its official website URL.
5. Inspect the RAG Retrieval Log. Confirm that linked course documents were discovered, accepted and converted into curriculum evidence passages.

## Validation performed

- Python syntax compilation: passed.
- Automated tests: see test output from the build environment. These tests do not establish live search, university-site accessibility, API quota, GraphRAG indexing or causal validity.
