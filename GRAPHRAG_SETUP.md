# CogNet Advisor — GraphRAG update

## What changed

This update replaces the two manually assembled NetworkX graph structures with graph structures built from Microsoft's official GraphRAG index and course-specific local retrieval.

- `cognet_graphrag.py` initializes and manages a Microsoft GraphRAG workspace, indexes the curriculum documents already collected by the existing `BackgroundRAGPreparer`, runs local GraphRAG queries, and loads the resulting entity/relationship tables.
- `app.py` keeps the existing Streamlit UI, FSLSM questionnaire, causal analysis, master causal explanation, learning-resource recommendations, cross-validation, reasoning trace, and seven-page PDF report. The curriculum discovery stage now searches in this order: (1) selected university, (2) other universities in the same country, and (3) international university websites.
- NetworkX remains as the in-memory graph/layout/rendering layer. It is **not** the retrieval engine. GraphRAG performs document indexing, entity/relationship extraction, community generation, and query-time local retrieval.
- The comprehensive graph now contains exactly three topic nodes for each candidate course. Topic probabilities are normalized within each course; graph attention is deterministically propagated over the learner → cognitive dimensions → courses → topics graph.
- Topics from a course with no collected curriculum source are explicitly marked as inferred/fallback. They must not be reported in a paper as source-grounded GraphRAG results.

## Runtime requirements

Microsoft GraphRAG currently documents Python 3.10–3.12. Use Python 3.11 if possible. GraphRAG indexing and local retrieval make LLM/embedding API calls and can incur cost.

## Installation

From the folder containing `app.py`:

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Set the OpenAI API key in the application sidebar, as in the original app. The GraphRAG manager writes the key into `graphrag_workspace/.env` at runtime and that file is git-ignored.

Run:

```bash
streamlit run app.py
```

On the first full analysis, the app will:

1. Search the selected university's official academic domain for each course syllabus, course outline, curriculum, and learning outcomes.
2. If no suitable source is accepted, search other local university domains.
3. If local sources are unavailable or unsuitable, search international university domains.
4. Download PDFs or scrape HTML pages, then validate course-title relevance and curriculum signals before accepting a source.
5. Preserve source URL, source tier, institution and extracted curriculum text for GraphRAG.
6. Initialize `graphrag_workspace` using the official `graphrag init` command.
7. Configure education-specific entity types (COURSE, TOPIC, LEARNING_OUTCOME, CONCEPT, SKILL, PREREQUISITE, etc.).
8. Run the official GraphRAG index pipeline.
9. Run a GraphRAG local query for each candidate course.
10. Build both graph visualizations and the existing PDF report.

The index is reused when the curriculum source hash is unchanged. It is rebuilt when source documents change.

## Source priority and evidence validation

Only university-domain candidates are considered for the three priority tiers. A page or PDF is accepted only when extracted text matches the course name and contains multiple curriculum indicators (for example, syllabus, course content, learning outcomes, credit hours, semester or assessment). Search-result snippets alone are never indexed as curriculum evidence. The accepted source tier and institution are retained in the GraphRAG input document. If no candidate passes validation, CogNet labels the course as semantic fallback rather than presenting generated topics as verified curriculum evidence.

## Important source-grounding rule

The app distinguishes:
- `GraphRAG-retrieved`: curriculum source exists and GraphRAG local retrieval or graph-neighbour evidence is available.
- `Source-backed; graph evidence sparse`: a curriculum source exists, but graph neighbourhood evidence is limited.
- `Inferred` / `Fallback`: no source-backed curriculum document was indexed for that course.

Only the first two statuses are based on collected curriculum documents. Keep the distinction in experiments and article reporting.

## Security

The uploaded previous environment example contained Neo4j credential fields. Those fields are intentionally not carried into this update. If those were real credentials, rotate/revoke them before further use. Keep `.env`, `.api_key`, and student-level dataset files out of Git and shared repositories.

## Validation performed

The generated Python files were syntax-compiled, and both graph visualization functions were smoke-tested with a synthetic three-course example. A live GraphRAG indexing run still requires your own API key, a supported Python version, installed dependencies, and actual course documents.

## Search reliability update (December 2026)

The curriculum discovery layer now retries DDGS using explicit metasearch engines
(Bing, Google, Brave, Mojeek, Startpage, Yahoo and DuckDuckGo), relaxes overly
restrictive query syntax once, and attempts public Bing/Google HTML result pages
if the metasearch layer returns no results. Search results remain discovery
candidates only: every page/PDF must still pass university-domain, course-name,
and curriculum-signal validation before it is stored as source-backed evidence.

When NUST is selected, CogNet also tries the official SEECS BS Computer Science
programme curriculum URL documented in the NUST Prospectus 2025. This deterministic
seed avoids making NUST discovery wholly dependent on third-party search engines.
The fetched page must pass the same validation rules; the seed is not treated as
proof that a course document was successfully retrieved.

The GraphRAG input manifest now retains source tier, institution, and source title
metadata along with source URL and extracted text.
