from pathlib import Path
import ast
source = Path(__file__).with_name("app.py").read_text()
tree = ast.parse(source)
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_prompt_guard_score_is_malicious")
module = ast.Module(body=[node], type_ignores=[])
ns = {}
exec(compile(module, "app.py", "exec"), ns)
check = ns["_prompt_guard_score_is_malicious"]
assert check(0.0005972149665467441, 0.5) is False
assert check(0.99, 0.5) is True
assert check(0.5, 0.5) is True
assert check(0.49, 0.5) is False
try:
    check(1.1, 0.5)
except ValueError:
    pass
else:
    raise AssertionError("Out-of-range score was accepted")
print("Prompt Guard numeric-score tests passed")
