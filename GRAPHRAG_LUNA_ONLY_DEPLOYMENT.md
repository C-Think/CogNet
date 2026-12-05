# CogNet — GPT-6 Luna-only Microsoft GraphRAG deployment

## Provider policy

- Microsoft GraphRAG indexing, entity/relationship extraction, community reports, and local search queries use the OpenAI-compatible GPT-6 Luna model configured by `OPENAI_API_KEY` and `OPENAI_MODEL`.
- GraphRAG embeddings use the local Sentence Transformers adapter (`LOCAL_EMBEDDING_MODEL`, default `sentence-transformers/all-MiniLM-L6-v2`).
- Groq remains available only to CogNet's separate reasoning layer. The GraphRAG manager is not passed a Groq key, does not write `GROQ_API_KEY` into the GraphRAG workspace, and has no Groq provider retry path.
- If GPT-6 Luna fails, GraphRAG reports the failure and remains unavailable. It does not silently change providers or mark source-passage fallback as a GraphRAG index.

## Important billing prerequisite

The Student 17/18 logs reported that the OpenAI API key had reached its configured spend limit. A code change cannot override an API billing/spend limit. Before expecting live indexing, ensure the OpenAI API project/key used by the deployed Streamlit app has available API spend. Do not paste the key into logs or chat.

## Deploy

Replace these files in the Streamlit repository with the matching files in this package:

- `app.py`
- `cognet_graphrag.py`
- `cognet_local_embeddings_api.py`
- `requirements.txt`

Keep existing Streamlit Secrets. `OPENAI_API_KEY` must be present and authorized for the selected model. `OPENAI_MODEL` should remain the model identifier your API endpoint actually supports (default in this package: `gpt-6-luna`). `GROQ_API_KEY` can remain configured for CogNet reasoning, but it is not read by the GraphRAG manager.

Commit and push, then reboot the Streamlit app. Generate a fresh report to force a new GraphRAG attempt if the prior index is not reusable.

## Expected diagnostic messages

Success path:

- `GraphRAG completion provider locked to openai / gpt-6-luna; embeddings: local ...`
- `Starting Microsoft GraphRAG indexing with GPT-6 Luna (OpenAI-only; Groq disabled for GraphRAG).`
- `Loaded GraphRAG index: N entities and M relationships.` where N > 0.
- `GraphRAG indexing succeeded using GPT-6 Luna ...`

Failure path:

- An explicit `GPT-6 Luna GraphRAG indexing failed ...` diagnostic.
- No Groq indexing or query attempt.
- If the API reports quota/billing/spend-limit exhaustion, restore API spend availability before retrying.

## Validation performed here

- Python compilation of `app.py`, `cognet_graphrag.py`, and `cognet_local_embeddings_api.py`.
- Regression tests for the OpenAI-only provider configuration, retry `max_retries > 1`, local embeddings configuration, absence of Groq credentials in the GraphRAG workspace, fail-closed behavior when the OpenAI key is missing, and no Groq retry after an OpenAI indexing failure.

A live Streamlit deployment, live GPT-6 Luna API request, and full Microsoft GraphRAG index were not run in this environment.
