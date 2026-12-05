# CogNet Advisor consolidated GPT-6 Luna GraphRAG repair

This package consolidates the latest available CogNet application source and the GraphRAG Luna-only repair.

## Included corrections
- Main CogNet primary model locked to `gpt-6-luna`.
- Microsoft GraphRAG model locked to `gpt-6-luna`; non-Luna model overrides are rejected.
- GraphRAG has no Groq fallback. Groq remains available only in the separate CogNet reasoning layer.
- GraphRAG embeddings use local Sentence Transformers `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), routed through the local OpenAI-compatible adapter.
- Removed legacy GraphRAG `gpt-4.1-mini` default and remote embedding model selection from runtime configuration.
- Exponential-backoff retry configuration corrected to `max_retries: 2`.
- Successful curriculum indexes are reused by source hash.
- Repeated failed indexing for an unchanged source corpus is paused for six hours to protect API credits. Remove `graphrag_workspace/.cognet_graphrag_failure.json` to retry immediately after fixing the cause.
- Existing source-passage fallback remains explicitly distinct from GraphRAG-grounded results.

## Deploy
Replace `app.py`, `cognet_graphrag.py`, `cognet_local_embeddings_api.py`, and `requirements.txt` in the repository with these files. Keep Streamlit Secrets. Remove obsolete `GRAPHRAG_MODEL` if present. Reboot the app.

## Billing prerequisite
The supplied Analytics screenshot showed $10.61 spend against a $5.00 organization spend limit and a $0.37 remaining API credit balance. Raise the organization/project spend limit as appropriate and ensure available API credit before a controlled indexing test. Code cannot override OpenAI billing limits.

## Test scope
Run `python test_graphrag_provider_config.py`. Tests cover model locking, OpenAI-only GraphRAG, local embedding configuration, retry validation, no Groq fallback, and failure cooldown. They do not execute a live OpenAI API call or prove successful deployment indexing.
