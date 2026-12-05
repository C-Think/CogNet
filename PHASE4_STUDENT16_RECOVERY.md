# CogNet — Student 16 Recovery Patch

## What this patch corrects

1. **Evidence hand-off bug:** the GraphRAG manager previously returned graph entities and relationships but omitted the original `evidence_passages` produced by curriculum ingestion. The topic extractor therefore received no page-addressable quotations even when source documents had been retrieved. The manager now passes these passages, their count, source URL, institution and title through to the course evidence object.
2. **GraphRAG outage fallback:** if Microsoft GraphRAG indexing fails, the app now preserves the independently retrieved university source documents and their page-addressable passages. The topic extractor can still extract and verify exact topic phrases from those original passages. Such topics are labelled `Curriculum-grounded (source passage)`, never `GraphRAG-grounded`.
3. **Model consistency:** GraphRAG's completion model now defaults to the configured GPT-6 Luna primary model instead of silently defaulting to `gpt-4.1-mini`. `GRAPHRAG_MODEL` can still explicitly override this setting.
4. **Diagnostics:** the GraphRAG exception and selected source-passage fallback mode are recorded in the reasoning trace and RAG log.

## Important distinction about embeddings

`LOCAL_EMBEDDING_MODEL` is used by CogNet's LangChain/Chroma retrieval path. Microsoft GraphRAG's CLI indexer has a separate embedding-model configuration. This patch does **not** claim that the local Sentence Transformers model is being used inside Microsoft GraphRAG. The GraphRAG workspace currently retains its configured embedding model (default `text-embedding-3-small`), which may require OpenAI embedding API access/credits. If that API is unavailable, the new source-passage fallback still allows strict curriculum-topic extraction from documents already retrieved by CogNet, but the Microsoft GraphRAG index itself remains unavailable.

## Deployment

Replace `app.py`, `cognet_graphrag.py`, and `requirements.txt` in the GitHub repository with the files in this package. Keep the existing Streamlit Secrets. Commit and push, then reboot Streamlit Cloud.

After redeployment, inspect the RAG log. It should show either a successful GraphRAG index or a specific `[GraphRAG] UNAVAILABLE` reason followed by `[Evidence fallback] Preserved original source passages...`. A topic may be marked curriculum-grounded only when its exact label is found in the original curriculum passage and its quote is source-verifiable.

## Validation scope

The package has passed Python syntax compilation, source-level regression assertions and ZIP integrity checks. No live OpenAI/Groq API call, university website retrieval, GraphRAG indexing or Streamlit Cloud deployment was executed in this environment.
