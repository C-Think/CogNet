from pathlib import Path
import ast
p=Path(__file__).with_name('app.py')
s=p.read_text(encoding='utf-8')
t=ast.parse(s)
classes={n.name:n for n in t.body if isinstance(n,ast.ClassDef)}
prep=classes['BackgroundRAGPreparer']
methods={n.name:n for n in prep.body if isinstance(n,ast.FunctionDef)}
assert '_discover_internal_curriculum_links' in methods
assert 'university_url' in ast.get_source_segment(s, methods['run'])
assert 'checking same-site linked documents' in ast.get_source_segment(s, methods['_process_html_url'])
assert 'topic_extraction_errors' in s
assert 'topic_validation_warnings' in s
assert 'gpt-6-luna' in s
assert 'ChatGroq' in s
assert 'with_fallbacks' in s
assert 'ChatOpenAI(model=primary, api_key=openai_key)' in s
assert 'gpt-3.5-turbo' not in s
assert 'Official university website URL (optional)' in s
print('PASS: Phase 1 topic diagnostics, Phase 2 bounded internal curriculum crawl, manual official-URL seed, and GPT-6 primary and Groq fallback routing are present.')
