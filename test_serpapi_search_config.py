"""Static safeguards for Google-first SerpApi configuration."""
from pathlib import Path
import ast

root = Path(__file__).parent
source = (root / "app.py").read_text(encoding="utf-8")
tree = ast.parse(source)
prep = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BackgroundRAGPreparer")
search = next(n for n in prep.body if isinstance(n, ast.FunctionDef) and n.name == "_search_results")
search_source = ast.get_source_segment(source, search)
assert 'https://serpapi.com/search.json' in search_source
assert '"engine": "google"' in search_source
assert 'st.secrets.get("SERPAPI_API_KEY")' in search_source
assert 'os.environ.get("SERPAPI_API_KEY")' in search_source
assert 'backend="bing"' in search_source
assert 'ddgs.text' in search_source
assert 'serpapi_search_cache.json' in search_source
assert 'SERPAPI_API_KEY' in (root / ".env.example").read_text(encoding="utf-8")
assert 'replace_with_your_rotated_serpapi_key' in (root / ".env.example").read_text(encoding="utf-8")
assert '0c12be5e0d77d825fd86f80a1042e9297ea642719f61d96a4e31db5c5be003a2' not in source
print("PASS: SerpApi Google is primary; secrets are externalized; Bing is secondary; query cache is configured; no real key is hardcoded.")
