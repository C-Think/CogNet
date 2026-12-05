from pathlib import Path

source = Path(__file__).with_name("app.py").read_text(encoding="utf-8")
assert 'DEFAULT_MODEL = "gpt-6-luna"' in source
assert 'DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"' in source
assert 'meta-llama/llama-prompt-guard-2-86m' in source
assert 'def prompt_guard_classify(text: str):' in source
assert 'def prompt_guard_filter_passages(passages, evidence):' in source
assert 'passages = prompt_guard_filter_passages(passages, evidence)' in source
assert 'kwargs["temperature"] = 0.2' not in source
assert 'prompt_guard_rejections' in source
print("Prompt Guard integration source checks passed.")
