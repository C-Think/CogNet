# Student 19 GraphRAG repair

## Evidence from the Student 19 deployment log

1. GPT-6 Luna attempt was rejected during GraphRAG config validation: `max_retries must be greater than 1 for Exponential Backoff retry`.
2. Groq fallback did start the index pipeline and processed all three documents, but graph extraction ended with `No entities detected during extraction`.
3. The local embedding adapter started and the local Sentence Transformers model was selected.
4. Curriculum source-passage fallback still preserved 38 course-specific passages; this is not a GraphRAG index.

## Changes in this repair

- Corrected GPT-6 Luna retry `max_retries` from 1 to 2. This removes the deterministic Pydantic configuration failure.
- Kept GPT-6 Luna as primary and Groq GPT-OSS 120B as fallback.
- Added bounded Groq extraction call arguments (`temperature=0`, `reasoning_effort=low`) for concise structured extraction. Groq documents JSON-schema structured-output support for `openai/gpt-oss-120b`; GraphRAG requires structured JSON output from non-OpenAI models.
- Added an explicit diagnostic when graph extraction returns zero entities.
- Kept local `sentence-transformers/all-MiniLM-L6-v2` embeddings and existing evidence fallback/report code.

## Replace

Replace the package files together: `app.py`, `cognet_graphrag.py`, `cognet_local_embeddings_api.py`, and `requirements.txt`. Do not deploy only the module. Reboot Streamlit after deployment.

## Validation boundary

The package tests validate syntax, configuration generation, and fallback control flow. They do not perform a live GPT-6 call, Groq call, GraphRAG indexing run, or Streamlit Cloud deployment. GraphRAG is only considered working when the next log reports a nonzero entity and relationship count and successful course retrieval.
