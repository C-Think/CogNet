"""Synthetic tests for generic entered-university priority."""
import ast
from pathlib import Path
from urllib.parse import urlparse

APP = Path(__file__).with_name('app.py')
tree = ast.parse(APP.read_text(encoding='utf-8'))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BackgroundRAGPreparer')
method_names = {'_host_is_university', '_university_domain_candidates', '_search_university_domain'}
methods = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in method_names]
ns = {'re': __import__('re')}
exec(compile(ast.Module(body=methods, type_ignores=[]), str(APP), 'exec'), ns)

host_is_university = ns['_host_is_university']
domains = ns['_university_domain_candidates']
assert host_is_university('www.szabist.edu.pk')
assert host_is_university('cs.uok.edu.pk')
assert host_is_university('example.ac.pk')
assert host_is_university('www.example.ac.uk')
assert not host_is_university('example.com')

assert 'szabist.edu.pk' in domains('SZABIST')
assert 'nust.edu.pk' in domains('National University of Sciences and Technology')
assert 'uok.edu.pk' in domains('University of Karachi')
assert 'iobm.edu.pk' in domains('Institute of Business Management')

class FakePreparer:
    _host_is_university = staticmethod(host_is_university)
    _university_domain_candidates = staticmethod(domains)
    def __init__(self): self.log=[]
    def _log(self, msg): self.log.append(msg)
    def _search_results(self, queries, max_results=8):
        assert any('SZABIST' in q for q in queries)
        assert any('Artificial Intelligence' in q and 'SZABIST' in q for q in queries)
        return [
            {'url':'https://www.szabist.edu.pk/courses/ai.pdf','title':'SZABIST AI course syllabus','snippet':'SZABIST BS Computer Science'},
            {'url':'https://other.edu.pk/ai.pdf','title':'SZABIST course copy','snippet':'Artificial Intelligence'},
            {'url':'https://example.com/szabist','title':'SZABIST syllabus','snippet':'course'},
        ]

# Bind the parsed method to the fake object.
FakePreparer._search_university_domain = ns['_search_university_domain']
fp=FakePreparer()
found=fp._search_university_domain('Artificial Intelligence','BS Computer Science','SZABIST','Pakistan')
assert len(found)==1, found
assert found[0]['url']=='https://www.szabist.edu.pk/courses/ai.pdf'
assert found[0]['source_tier']=='selected_university'
assert found[0]['institution']=='SZABIST'
assert any('entered university' in line.lower() for line in fp.log)

# Verify there is no institution-specific NUST special case in selected-tier discovery.
source=APP.read_text(encoding='utf-8')
selected=source[source.index('    def _search_university_domain'):source.index('    def _search_course_outline')]
assert 'uni_key' not in selected and 'nust' not in selected.lower(), selected
print('PASS: generic institution-name/acronym domain derivation; .edu/.ac country domains; selected-university host filtering; no NUST-only branch.')
