# CogNet Advisor — GPT-6 Luna-only GraphRAG deployment

## Provider policy

- Microsoft GraphRAG indexing, entity extraction, relationship extraction, community reports, and GraphRAG queries use **OpenAI GPT-6 Luna only** (`gpt-6-luna`).
- GraphRAG has **no Groq fallback**. If OpenAI billing, model access, or API execution fails, GraphRAG reports unavailable and the existing source-passage evidence fallback remains clearly labelled as non-GraphRAG evidence.
- CogNet's separate reasoning layer may use GPT-6 Luna as primary and Groq as its fallback. That fallback is not passed into GraphRAG.
- GraphRAG embeddings use the local `sentence-transformers/all-MiniLM-L6-v2` adapter (384 dimensions). The GraphRAG config and initialization no longer select `text-embedding-3-small` or `ada` embeddings.

## Important billing note

The supplied OpenAI Analytics screenshot showed organization spend of **$10.61 against a $5.00 December 2026 organization spend limit**, with the limit indicator locked. The billing overview also showed $0.37 credit remaining and auto-reload off. Even with correct code, GPT-6 Luna GraphRAG requests may be rejected until the organization/project spending limit and available API credits permit requests. A code change cannot override a billing restriction.

Before running an index, check:

1. Billing overview: available API credit.
2. Analytics / Limits: organization and project spend limits.
3. Usage: GPT-6 Luna input/output line items.

Do not repeatedly generate reports to test indexing while billing is blocked.

## Deployment files

Replace the corresponding files in the Streamlit/GitHub application with the files in this package:

- `app.py`
- `cognet_graphrag.py`
- `cognet_local_embeddings_api.py`
- `requirements.txt`

Keep the existing application secrets, `APP_PASSWORD`, `OPENAI_API_KEY`, and `GROQ_API_KEY`. Do not paste secrets into source files or logs.

Remove any obsolete `GRAPHRAG_MODEL` setting from Streamlit Secrets/environment if present. The application now locks the primary model to `gpt-6-luna` and logs when an `OPENAI_MODEL` override is ignored. No legacy `gpt-4.1-mini` GraphRAG default remains.

## Credit-protection behavior

- A successful curriculum index is reused when the source hash is unchanged.
- After an indexing failure, the same source hash is not automatically re-indexed for six hours. This prevents each student's report generation from repeatedly spending API credits on the same failing index.
- To retry immediately after fixing billing/configuration, remove `graphrag_workspace/.cognet_graphrag_failure.json` from the deployed app's persistent workspace, then run one controlled test.
- A changed curriculum source hash can trigger a fresh index.

## Verification log

A successful run should report:

- `GraphRAG completion provider locked to openai / gpt-6-luna`
- `GraphRAG embeddings use local model sentence-transformers/all-MiniLM-L6-v2`
- `Starting Microsoft GraphRAG indexing with GPT-6 Luna (OpenAI-only; Groq disabled for GraphRAG)`
- A nonzero loaded entity count and relationship count
- A successful GPT-6 Luna GraphRAG query for a course

A generated PDF alone is not evidence that GraphRAG indexed successfully. The report must show a real nonzero entity/relationship index and successful retrieval.

## Validation scope

The included tests validate source configuration, fail-closed provider behavior, retry settings, and the no-Groq GraphRAG policy. They do not constitute a live OpenAI API request or a deployed GraphRAG indexing test. A live test requires a valid API key, sufficient billing allowance, and a compatible GraphRAG runtime.
