# CogNet Advisor — urgent Phase 4 retrieval reliability update

## Included
- Starts from the uploaded deployed `app (5).py` and preserves its existing FSLSM, Streamlit, causal AI, graph, report and model-routing functionality.
- Keeps GPT-6 Luna as primary and the configured Groq chat model as automatic fallback.
- Keeps `meta-llama/llama-prompt-guard-2-86m` as the Prompt Guard default and local `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Fixes university-domain discovery so the bounded university-domain queries are actually submitted (previously only the first two generic queries were sent).
- Fixes page-level curriculum evidence selection: course name must anchor a page in the source, and curriculum pages within two pages of that anchor can be retained. Each accepted topic still must appear verbatim in its original source passage; unsupported topics remain inferred.
- Adds evidence-retrieval diagnostics to the reasoning trace.

## Deploy today
1. Replace the deployed `app.py` with this package's `app.py`.
2. Replace `cognet_graphrag.py` with the included matching file.
3. Keep the existing Streamlit Secrets. Do not paste API keys into source code.
4. Ensure the repository's `requirements.txt` includes the included dependencies. Commit and redeploy.
5. Run one test student and inspect the RAG Retrieval Log before running the remaining assessments.

## Important constraints
- Search discovery still requires a working SerpApi key or the secondary DDGS/Bing provider. The code cannot restore exhausted provider credits.
- Microsoft GraphRAG indexing still requires its configured supported LLM/embedding credentials. Local Chroma embeddings do not automatically replace Microsoft GraphRAG's embedding backend.
- Prompt Guard is a security classifier, not the Groq fallback chat model. A 429/unavailable scan is logged; it must not be reported as a successful BENIGN classification.
- Do not interpret the current low EconML R-Score as reliable causal evidence. The app's warning should remain visible.

## Validation
The source files were syntax-compiled with Python 3.12. Live Streamlit Cloud, API quota, university website, GraphRAG indexing and end-to-end report generation were not available for validation in this environment.
