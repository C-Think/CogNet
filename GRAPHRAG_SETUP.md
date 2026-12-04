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

A source document being available and a GraphRAG index containing many entities are not sufficient to prove that a specific topic is in a specific course syllabus. The application now distinguishes:
- `GraphRAG-grounded`: the topic title is supported by a verbatim quote in a course-specific source passage, the quote is found in an indexed GraphRAG text unit, and a retrieved GraphRAG entity matches the topic.
- `Curriculum-grounded (source passage)`: a verbatim quote and topic title are supported by a course-specific source passage, but the indexed text-unit/entity match is incomplete.
- `Inferred`: no verifiable course-specific passage supports the topic. Such a node is not presented as source-grounded even when the global GraphRAG index is available.

The reasoning trace records the source page, quote, matching entity and text-unit ID when available. Keep these distinctions in experiments and article reporting.

## Security

The uploaded previous environment example contained Neo4j credential fields. Those fields are intentionally not carried into this update. If those were real credentials, rotate/revoke them before further use. Keep `.env`, `.api_key`, and student-level dataset files out of Git and shared repositories.

## Validation performed

The generated Python files were syntax-compiled, and both graph visualization functions were smoke-tested with a synthetic three-course example. A live GraphRAG indexing run still requires your own API key, a supported Python version, installed dependencies, and actual course documents.

## Google-first curriculum search (December 2026)

The primary discovery provider is Google Search through SerpApi. Configure
`SERPAPI_API_KEY` in Streamlit Cloud → Manage App → Settings → Secrets, or as an
environment variable for local development. Do not put a real key in source code,
`.env.example`, GitHub, screenshots, or reports. The application reads the key
from Streamlit Secrets first and then the environment.

The SerpApi integration calls `https://serpapi.com/search.json` with
`engine=google`, `gl=pk`, and `hl=en`, and parses organic result URLs, titles,
and snippets. It makes at most two selected-university searches per course, then
one regional and one international search only when the higher-priority tier has
no validated source. For a three-course assessment, the upper bound is therefore
12 successful search requests before cache hits, and often fewer. SerpApi's free
plan is advertised as 250 searches per month; monitor usage in the SerpApi
account dashboard.

Search responses are cached locally for seven days by exact query and locale so
Streamlit reruns and repeated assessments do not consume another search when the
same query is reused. SerpApi also documents a one-hour provider cache for
identical requests. If Google/SerpApi is unavailable (network error, invalid key,
or provider error), the application uses Bing through DDGS as a secondary
provider. A successful Google response with zero organic results is treated as a
valid empty response and the next query/priority tier is attempted; it does not
repeat the same query against DuckDuckGo.

Search results are discovery candidates only. Every page/PDF must still pass
university/domain, course-name, and curriculum-content validation before it is
stored as source-backed evidence. The entered university remains Tier 1,
followed by other universities in the same country, then international
universities. Semantic fallback remains the last resort after those tiers have
been attempted; it must never be labelled as verified curriculum evidence.

The selected-university discovery logic is institution-agnostic. It derives
likely academic hostnames from the university name and acronym entered by the
student, then searches those official-domain candidates first. No single
institution is privileged or hardcoded. Domain guesses are discovery hints only;
retrieved documents must still pass source, course-relevance, and curriculum
validation before being accepted.

The GraphRAG input manifest now retains source tier, institution, and source title
metadata along with source URL and extracted text.


## Retrieval performance update

The retrieval workflow now attempts the university entered in the student profile
first, for every institution name. It derives likely official domains from the
entered name and acronym, and filters Tier 1 candidates to matching academic hosts.
If a selected-university source passes curriculum validation, searches for other
local and international universities are skipped for that course. PDF text
extraction is cached during the assessment so a multi-course prospectus is not
parsed repeatedly.

If the selected-university sources fail validation, fallback discovery is limited
to a smaller number of queries with shorter network timeouts. This reduces waiting
without treating search snippets or inferred topics as verified curriculum evidence.

GraphRAG indexing uses `gpt-4.1-mini` by default, independently of the app's
interactive model label. To override it, set `GRAPHRAG_MODEL` in the deployment
environment to a model identifier supported by your API account. The first
GraphRAG index build can still take several minutes because standard GraphRAG
performs LLM-based entity and relationship extraction; subsequent unchanged
corpora reuse the saved index when the deployment filesystem retains it.


## Topic-level evidence grounding update

The topic extraction stage now separates document availability from course-specific evidence. PDF extraction retains page numbers and creates evidence passages only from pages that mention the requested course and contain curriculum-like content. HTML sources use course-matched passages without inventing page numbers.

For each course, CogNet still creates exactly three topic nodes, but a node is labelled `GraphRAG-grounded` only when all of the following are present: (1) a verbatim evidence quote that can be found in a course-specific source passage, (2) a matching indexed GraphRAG text unit, and (3) a matching retrieved GraphRAG entity. If the quote is verifiable in the source but no matching GraphRAG text unit/entity is available, the node is labelled `Curriculum-grounded (source passage)`. If the source passage cannot support it, the node remains `Inferred`.

The reasoning trace records the source page, verbatim quote, matching entity and text-unit ID when available. Page 3 of the PDF report now reports how many of the three topics per course are grounded and the supporting PDF page numbers. This prevents the presence of a large global GraphRAG entity/relationship count from being misrepresented as evidence for a particular course topic.

A university prospectus that merely lists course titles may pass broad document discovery but will not ground detailed topics unless the course-specific page passages actually contain the supporting content. In that case, the application correctly keeps topics inferred and the researcher should locate the actual course outline/syllabus.

## Validation performed for this update

- Python syntax compilation passed for `app.py` and `cognet_graphrag.py`.
- Synthetic tests passed for page-aware course passage extraction, exact-quote validation, GraphRAG text-unit matching, and the rule that unsupported graph entities remain inferred.
- No live university download, Streamlit Cloud run, or paid GraphRAG indexing call was executed in this environment.

## Strict topic validation update (December 2026)

Topic labels are now checked against a stricter set of rules to prevent institution/program metadata from being reported as curriculum topics. University names, countries, colleges, departments, degree/program labels, navigation labels, and the course title itself are rejected as topic nodes. A proposed topic must appear verbatim in its supporting quote, and the quote must come from a passage containing explicit curriculum context (for example, course contents, topics, syllabus, course outline, modules, lecture topics, or learning outcomes).

A topic is labelled `GraphRAG-grounded` only when the source quote is present in a curriculum-context passage, an indexed GraphRAG text unit contains the quote, a typed educational entity (`TOPIC`, `CONCEPT`, `SKILL`, `LEARNING_OUTCOME`, etc.) matches the topic, and a retrieved graph relationship connects that entity to the course seed. If the source supports the topic but the GraphRAG entity/text-unit/relationship chain is incomplete, it is labelled `Curriculum-grounded (source passage)`. If the source does not support it, the node remains `Inferred`.

This intentionally makes the evidence label more conservative. A prospectus page that only mentions a university, department, degree, or programme title must not produce grounded topic nodes. The application still creates exactly three nodes per course so the graph layout and attention calculations remain compatible; unsupported nodes are visibly marked inferred. Topic-validation rejections are added to the reasoning trace for auditability.

### Validation performed for strict topic validation

- `py_compile` passed for both application modules.
- Synthetic tests verify that institution names, Computer Science and the course title are rejected as topics.
- Synthetic tests verify that a genuine topic requires an exact quote in a curriculum-context passage.
- Synthetic tests verify that `GraphRAG-grounded` additionally requires a typed topic entity, indexed text unit, and course-linked relationship.
- Synthetic tests verify that a non-curriculum navigation passage cannot ground a topic.
- No live university retrieval or Streamlit Cloud run was performed in this environment.


## Dynamic university prioritization (current update)

The university entered in the student profile is always the first retrieval tier.
The application derives likely academic domains from the entered institution name
and acronym (for example, `SZABIST`, `NUST`, `University of Karachi`, or `Institute
of Business Management`). No institution-specific branch is required. Candidate
URLs are discovery hints only: downloaded curriculum content must still pass
institution/domain, course-relevance, and curriculum-content validation. If the
entered university has no validated source for a course, retrieval proceeds to
other universities in the same country and then international universities.
Fallback sources retain their actual institution/source tier and must never be
labelled as curriculum from the student's selected university.


## Topic-level source evidence matching (latest update)

The evidence pipeline now preserves page context while creating curriculum passages.
It no longer splits every sentence independently, because headings such as "Course
Contents" are often separated from the topic list in PDF extraction. Adjacent
paragraphs are joined into overlapping, page-addressable windows.

GraphRAG text-unit matching uses token containment plus a Jaccard check. This is
necessary because GraphRAG text units are chunks and are usually shorter than the
source-page window; a complete source passage will not necessarily occur verbatim
inside one text unit.

Topic labels still must occur in the original university source passage. If the
model's proposed quote is not an exact source substring, the application attempts
to locate the topic phrase in the original passage and creates a verbatim excerpt
from that source. It never uses an LLM paraphrase as the displayed source quotation.

Evidence labels remain conservative:
- `GraphRAG-grounded`: source passage + matching GraphRAG text unit + typed topic entity
  + a retrieved relationship connecting the topic entity to the course.
- `Curriculum-grounded (source passage)`: the source itself supports the topic, but
  one or more GraphRAG graph-link checks are unavailable.
- `Inferred`: no valid course-specific source passage supports the topic.

The GraphRAG index is still built from the source-backed course documents. If the
source documents have not changed, the existing index can be reused; if curriculum
documents change, rebuild the index so text units correspond to the new source.


### SerpApi key safety and quota

If a SerpApi key is accidentally exposed in a chat, screenshot, source file, or
repository, revoke it and create a replacement. Only add the replacement as
`SERPAPI_API_KEY` in Streamlit Secrets. Do not share it in chat. The local search
cache is stored under `cache/`, which is git-ignored; it may be ephemeral on a
cloud deployment, so provider-side caching can also help with repeated exact
queries.
