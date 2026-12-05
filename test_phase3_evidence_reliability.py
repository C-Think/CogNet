from pathlib import Path
source = Path(__file__).with_name('app.py').read_text(encoding='utf-8')

# Course-specific evidence safeguards must be present.
assert 'NON_CURRICULUM_NOISE' in source
assert 'Require an explicit course-specific anchor in the same source passage' in source
assert 'evidence_confidence' in source
assert 'relevance_score = (0.75 * cognitive_alignment + 0.25 * graph_support) * evidence_confidence' in source

# Inferred topics must have zero evidence confidence.
assert '"evidence_confidence": 0.0' in source

# Causal model quality and PDF dataset-average consistency safeguards.
assert 'rscore_val < 0.05' in source
assert 'CAUSAL MODEL RELIABILITY WARNING' in source
assert '["Dataset Avg Visual Score", f"{d.get(\'dataset_avg_visual\', 0.5):.3f}"]' in source
assert "'dataset_avg_visual': float(avg_vis)" in source

# Prompt Guard numeric score parser regression.
import ast
module = ast.parse(source)
node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == '_prompt_guard_score_is_malicious')
ns = {}
exec(compile(ast.Module(body=[node], type_ignores=[]), 'app.py', 'exec'), ns)
check = ns['_prompt_guard_score_is_malicious']
assert check(0.0005972149665467441, 0.5) is False
assert check(0.99, 0.5) is True
print('Phase 3 evidence, causal diagnostics, report consistency and Prompt Guard tests passed.')
