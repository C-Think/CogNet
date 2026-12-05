import ast, json, re
from pathlib import Path
import numpy as np
APP=Path(__file__).with_name('app.py')
tree=ast.parse(APP.read_text(encoding='utf-8'))
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_extract_three_course_topics')
class Chain:
    def __or__(self, other): return self
class PromptTemplate:
    @staticmethod
    def from_messages(messages): return Chain()
class Message:
    def __init__(self, content): self.content=content
class Parser: pass
quote='Artificial Intelligence course contents: Machine Learning, Neural Networks, and Search Algorithms.'
proposals=[
 {'topic':'NUST','description':'University','evidence_quote':'Artificial Intelligence course contents: NUST.'},
 {'topic':'Artificial Intelligence','description':'Course title','evidence_quote':'Artificial Intelligence course contents: Artificial Intelligence.'},
 {'topic':'COMPUTER SCIENCE','description':'Department','evidence_quote':'Artificial Intelligence course contents: COMPUTER SCIENCE.'},
 {'topic':'Machine Learning','description':'A curriculum topic','evidence_quote':quote,'source_page':25},
 {'topic':'Neural Networks','description':'A curriculum topic','evidence_quote':quote,'source_page':25},
]
ns={'re':re,'np':np,'json':json,'ChatPromptTemplate':PromptTemplate,'SystemMessage':Message,'HumanMessage':Message,'StrOutputParser':Parser,
    'safe_llm_call':lambda chain, inputs: json.dumps(proposals),'_parse_json_array':lambda raw: json.loads(raw),
    'prompt_guard_filter_passages':lambda passages, evidence: passages}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(APP),'exec'),ns)
extract=ns['_extract_three_course_topics']
passages=[{'page':25,'text':quote}]
entities=[
 {'title':'Machine Learning','type':'TOPIC','description':'Machine Learning algorithms','graph_support':0.8},
 {'title':'Neural Networks','type':'CONCEPT','description':'Neural Networks','graph_support':0.7},
 {'title':'NUST','type':'ORGANIZATION','description':'University','graph_support':1.0},
]
relationships=[{'source':'Artificial Intelligence','target':'Machine Learning','description':'course covers machine learning'},
               {'source':'Artificial Intelligence','target':'Neural Networks','description':'course covers neural networks'}]
units=[{'text_unit_id':'tu-25','text':quote}]
evidence={'evidence_passages':passages,'graph_entities':entities,'graph_relationships':relationships,
          'graph_text_units':units,'seed_entities':['Artificial Intelligence'],'source_url':'https://example.edu.pk/ai.pdf'}
result=extract('Artificial Intelligence',evidence,{},object())
assert [x['topic'] for x in result[:2]]==['Machine Learning','Neural Networks'], result
assert all(x['evidence_status']=='GraphRAG-grounded' for x in result[:2]), result
assert all('NUST' not in x['topic'] and x['topic']!='Artificial Intelligence' for x in result), result
assert result[2]['evidence_status'].startswith('Inferred'), result
assert evidence.get('topic_validation_warnings'), 'expected rejection warnings'

# A real curriculum quote without a matching GraphRAG topic entity is source-grounded, not GR-grounded.
evidence2={'evidence_passages':passages,'graph_entities':[],'graph_relationships':[],
           'graph_text_units':[],'seed_entities':['Artificial Intelligence'],'source_url':'https://example.edu.pk/ai.pdf'}
result2=extract('Artificial Intelligence',evidence2,{},None)
assert all(x['evidence_status'].startswith('Inferred') for x in result2), result2

# A curriculum passage without a course-content/outline context must not ground topics.
evidence3={'evidence_passages':[{'page':25,'text':'NUST Departments Computer Science Software Engineering Artificial Intelligence'}],
           'graph_entities':entities,'graph_relationships':relationships,'graph_text_units':units,
           'seed_entities':['Artificial Intelligence']}
result3=extract('Artificial Intelligence',evidence3,{},object())
assert all(x['evidence_status'].startswith('Inferred') for x in result3), result3
print('PASS: rejects university/department/course-title false positives; requires curriculum context, exact topic phrase, typed graph entity, indexed text unit and course relationship for GR status.')
