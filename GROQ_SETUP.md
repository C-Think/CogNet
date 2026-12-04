# CogNet Advisor — Groq + local embeddings setup

## Changes
- Sidebar provider selector: Groq (default) or OpenAI.
- Groq chat integration through `langchain-groq`.
- Local Sentence Transformers embeddings for Chroma; no OpenAI embedding credits required.
- SerpApi search remains independent from the LLM provider.
- Existing FSLSM, course analysis, NetworkX visualizations, EconML causal inference, recommendations, and PDF-report code paths are retained.

## Streamlit Community Cloud secrets

```toml
LLM_PROVIDER = "Groq"
GROQ_API_KEY = "YOUR_NEW_GROQ_KEY"
GROQ_MODEL = "openai/gpt-oss-120b"

# Optional OpenAI alternative and current Microsoft GraphRAG credential
OPENAI_API_KEY = "YOUR_OPENAI_KEY"
OPENAI_MODEL = "gpt-4.1-mini"

# Curriculum search (not an LLM key)
SERPAPI_API_KEY = "YOUR_SERPAPI_KEY"
```

Do not put real keys in source code, commit them, or paste them into chat. Revoke any key exposed in chat and use a newly generated key.

## Local install

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads `sentence-transformers/all-MiniLM-L6-v2`; this requires internet access and sufficient disk/RAM.

## GraphRAG limitation

The current `cognet_graphrag.py` initializes Microsoft GraphRAG with an OpenAI-compatible generation and embedding configuration. This update deliberately does not pass a Groq chat key as an OpenAI embedding credential. Therefore, Groq powers the CogNet application LLM and local Sentence Transformers power Chroma/local RAG, but GraphRAG indexing is attempted only when a separate `OPENAI_API_KEY` is configured. Without it, the log clearly reports GraphRAG as not indexed; it does not falsely claim an index exists. The existing strict evidence behavior remains in place.

## Search limitation

Groq is not a web-search API and cannot replace SerpApi. If SerpApi credits are exhausted, curriculum discovery still needs another search provider or source documents supplied to CogNet. The search implementation is unchanged in this update.

## Validation

Run `python -m py_compile app.py cognet_graphrag.py` and `python -m pytest -q`. Syntax/tests do not verify live API credentials; test those in Streamlit and inspect the RAG log.
