"""Synthetic tests for page-window and GraphRAG text-unit evidence matching."""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).parent
app_tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
gr_tree = ast.parse((ROOT / "cognet_graphrag.py").read_text(encoding="utf-8"))

prep_cls = next(n for n in app_tree.body if isinstance(n, ast.ClassDef) and n.name == "BackgroundRAGPreparer")
passage_node = next(n for n in prep_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_build_evidence_passages")
passage_node.decorator_list = []
ns = {"re": re}
exec(compile(ast.Module(body=[passage_node], type_ignores=[]), "app.py", "exec"), ns)
build_passages = ns["_build_evidence_passages"]

# Heading and topic list are separate paragraphs: the old sentence splitter
# detached them and caused valid course topics to fail curriculum-context checks.
pages = [{
    "page": 7,
    "source_kind": "pdf_page",
    "text": (
        "Artificial Intelligence\n\n"
        "Course Contents\n\n"
        "Search algorithms\n"
        "Knowledge representation\n"
        "Machine learning and neural networks\n"
        "Assessment: projects and examinations"
    ),
}]
passages = build_passages("Artificial Intelligence", pages)
assert passages, "expected a course-specific curriculum passage"
joined = "\n".join(x["text"] for x in passages).lower()
assert "course contents" in joined
assert "machine learning" in joined
assert passages[0]["page"] == 7

# Extract the GraphRAG text-unit matcher without importing GraphRAG's full runtime.
gr_cls = next(n for n in gr_tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphRAGManager")
matcher_node = next(n for n in gr_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_match_graph_text_units")
matcher_node.decorator_list = []
ns2 = {"List": list, "Dict": dict, "Any": object, "hashlib": __import__("hashlib")}
exec(compile(ast.Module(body=[matcher_node], type_ignores=[]), "cognet_graphrag.py", "exec"), ns2)

class FakeManager:
    text_units = None
    def _normalize(self, value):
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

fake = FakeManager()
fake.text_units = __import__("pandas").DataFrame([
    {"id": "unit-1", "text": "Course Contents Search algorithms Knowledge representation Machine learning and neural networks."},
    {"id": "unit-2", "text": "Unrelated admissions information campus contact details."},
])
matched = ns2["_match_graph_text_units"](fake, passages)
assert matched and matched[0]["text_unit_id"] == "unit-1", matched
assert matched[0]["passage_overlap"] >= 0.55
print("PASS: heading/topic paragraph context is retained; partial GraphRAG text-unit chunks match by token containment.")
