# CogNet GraphRAG Provider Repair

## Root cause

Student 17's report shows Microsoft GraphRAG's indexing command failing during validation of `default_completion_model` because the OpenAI API key had reached its configured spend limit. CogNet's GPT-6-to-Groq fallback is a LangChain runtime fallback; it does not automatically configure GraphRAG's separate indexing process.

## This repair

- GraphRAG completion workflows use GPT-6 Luna via OpenAI as the primary provider. If the primary indexing run fails, the same source corpus is retried with LiteLLM's Groq provider and `openai/gpt-oss-120b`.
- GraphRAG embeddings are routed to a localhost OpenAI-compatible endpoint backed by `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). No OpenAI embedding API is called by GraphRAG.
- The local embedding adapter runs as a separate Python process so it remains available to the GraphRAG CLI subprocess.
- Every completion/embedding workflow reference in the generated GraphRAG settings is redirected to the selected provider model IDs.
- The source corpus/index hash includes the provider configuration version so a previous OpenAI-built or failed index is not silently reused.
- An empty entity table is treated as an indexing failure, not a successful zero-entity index.
- Original source-passage evidence and existing source-only fallback are preserved.

## Streamlit Secrets

Keep the existing values and ensure these are present:

```toml
OPENAI_API_KEY = "your-openai-key"
OPENAI_MODEL = "gpt-6-luna"
GROQ_API_KEY = "your-groq-key"
GROQ_MODEL = "openai/gpt-oss-120b"
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

`OPENAI_API_KEY` is used for GPT-6 Luna as the primary model in both CogNet and GraphRAG. `GROQ_API_KEY` is used only when the GPT-6 Luna indexing attempt or a primary-provider GraphRAG query fails. The active provider is recorded in the RAG log. Local embeddings are used for both providers.

## Deployment

Replace these files in the repository root:

- `app.py`
- `cognet_graphrag.py`
- `cognet_local_embeddings_api.py`
- `requirements.txt`

Commit and push, then reboot Streamlit Cloud. The first indexing run downloads the local embedding model and may take longer. Allow the first run to complete.

## What to verify in the next RAG log

Expected messages include:

- `GraphRAG embeddings use local model sentence-transformers/all-MiniLM-L6-v2 at localhost:...`
- `GraphRAG completion provider configured: openai / gpt-6-luna` for the primary attempt.
- If primary fails: `GPT-6 Luna primary failed; retrying GraphRAG indexing with Groq fallback.`
- The successful provider is logged after nonempty graph tables are loaded.
- Successful GraphRAG indexing and nonzero entities/relationships.

If it fails, inspect `graphrag_workspace/local_embeddings_server.log` and the `[GraphRAG]` log. Do not mark GraphRAG as available unless `entities.parquet` and `relationships.parquet` load and the entity table is nonempty.

## Validation scope

Local validation covers syntax, provider configuration generation, environment isolation and package integrity. No live Groq call, Hugging Face model download, GraphRAG indexing, university retrieval or Streamlit Cloud deployment was performed in this environment. Groq structured-output compatibility and your account's model access must be verified in the deployed run.


## Provider priority correction

GraphRAG now follows the same priority as CogNet: `OPENAI_MODEL` (default `gpt-6-luna`) via OpenAI is the primary completion provider. If the primary indexing run fails, the manager rewrites the GraphRAG completion configuration to `GROQ_MODEL` (default `openai/gpt-oss-120b`) and retries the same corpus. Local Sentence Transformers embeddings remain active for both attempts. The active provider is recorded in the RAG log. Query-time failures also retry through Groq when the active provider is OpenAI.

The fallback is performed at the GraphRAG indexing-run boundary, not as simultaneous model execution. If GPT-6 Luna is out of quota, GraphRAG will attempt it first, record the failure, and then retry with Groq. A valid OpenAI key is still needed for the primary attempt; a spend-limit error is handled as a fallback trigger.
