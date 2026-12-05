from pathlib import Path

p = Path(__file__).with_name('app.py')
s = p.read_text(encoding='utf-8')
assert 'candidates = self._search_results(queries, max_results=12)' in s
assert 'meta-llama/llama-prompt-guard-2-86m' in s
assert 'sentence-transformers/all-MiniLM-L6-v2' in s
assert 'DEFAULT_MODEL = "gpt-6-luna"' in s
assert 'DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"' in s
assert 'eligible_pages.update(range(max(0, anchor_idx - 2)' in s
assert 'topic phrase not verifiable in original source text' in s
print('Phase 4 source assertions passed.')
