from pathlib import Path

APP = Path(__file__).with_name('app.py').read_text(encoding='utf-8')
GR = Path(__file__).with_name('cognet_graphrag.py').read_text(encoding='utf-8')

# GraphRAG results must hand original, page-addressable passages to topic extraction.
assert '"evidence_passages": evidence_passages' in GR
assert '"course_specific_evidence_count": len(evidence_passages)' in GR

# GraphRAG failure must preserve the source evidence already fetched by the RAG preparer.
assert 'fallback_courses = {}' in APP
assert 'document.get("evidence_passages", [])' in APP
assert '"retrieval_mode": "source_passage_fallback"' in APP
assert 'Curriculum-grounded (source passage)' in APP

# The same configured primary model is used for GraphRAG rather than silently selecting GPT-4.1-mini.
assert 'groq_api_key=_get_secret_or_env("GROQ_API_KEY", "")' in APP
assert 'local_embedding_model=_get_secret_or_env(' in APP
assert 'self.groq_api_key' in GR
assert 'self.embedding_api_base' in GR
assert 'sentence-transformers/all-MiniLM-L6-v2' in GR

# Security classifier and strict evidence checks remain present.
assert 'prompt_guard_filter_passages(passages, evidence)' in APP
assert 'topic label must appear verbatim' in APP
print('PASS: Student 16 source-passage recovery and model-routing assertions')
