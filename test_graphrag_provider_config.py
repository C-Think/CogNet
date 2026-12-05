"""Regression tests for GPT-6 Luna primary, Groq fallback, and local embeddings."""
import tempfile
from pathlib import Path
import yaml
from cognet_graphrag import GraphRAGManager


def _manager(tmp):
    manager = GraphRAGManager(
        tmp, api_key="openai-primary-test-key", model_name="gpt-6-luna",
        groq_api_key="groq-fallback-test-key", groq_model="openai/gpt-oss-120b",
        local_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    manager.root.mkdir(parents=True)
    manager.embedding_api_base = "http://127.0.0.1:8765/v1"
    (manager.root / "settings.yaml").write_text(
        "completion_models: {}\nembedding_models: {}\nextract_graph:\n  completion_model_id: old\nembed_text:\n  embedding_model_id: old\n",
        encoding="utf-8")
    return manager


def test_gpt6_primary_config():
    with tempfile.TemporaryDirectory() as tmp:
        manager = _manager(tmp)
        manager._write_provider_settings("openai")
        config = yaml.safe_load((manager.root / "settings.yaml").read_text())
        completion = config["completion_models"]["default_completion_model"]
        assert completion["model_provider"] == "openai"
        assert completion["model"] == "gpt-6-luna"
        assert completion["api_key"] == "${OPENAI_API_KEY}"
        assert completion["retry"]["max_retries"] > 1
        embedding = config["embedding_models"]["default_embedding_model"]
        assert embedding["api_base"] == manager.embedding_api_base
        assert embedding["api_key"] == "cognet-local-embedding"
        env_text = (manager.root / ".env").read_text()
        assert "OPENAI_API_KEY=openai-primary-test-key" in env_text
        assert "GROQ_API_KEY=groq-fallback-test-key" in env_text


def test_groq_fallback_config():
    with tempfile.TemporaryDirectory() as tmp:
        manager = _manager(tmp)
        manager._write_provider_settings("groq")
        config = yaml.safe_load((manager.root / "settings.yaml").read_text())
        completion = config["completion_models"]["default_completion_model"]
        assert completion["model_provider"] == "groq"
        assert completion["model"] == "openai/gpt-oss-120b"
        assert completion["api_key"] == "${GROQ_API_KEY}"
        assert completion["retry"]["max_retries"] > 1
        assert completion["call_args"]["temperature"] == 0.0
        assert completion["call_args"]["reasoning_effort"] == "low"


def test_app_passes_gpt6_as_graphrag_primary():
    app = Path(__file__).with_name("app.py").read_text(encoding="utf-8")
    assert 'model_name=get_model_name() or DEFAULT_MODEL' in app
    assert 'model_name=_get_secret_or_env("GROQ_MODEL", DEFAULT_GROQ_MODEL)' not in app




def test_build_index_retries_groq_after_primary_failure():
    from unittest.mock import patch
    from cognet_graphrag import GraphRAGError
    with tempfile.TemporaryDirectory() as tmp:
        manager = _manager(tmp)
        manager._ensure_workspace = lambda: None
        manager._write_input_documents = lambda docs: (manager.root / '.cognet_source_hash').write_text('test-hash') or 'test-hash'
        calls = {'count': 0}
        def fake_cli(args, timeout=3600):
            calls['count'] += 1
            if calls['count'] == 1:
                raise GraphRAGError('simulated OpenAI quota exhaustion')
            return 'index complete'
        def fake_load():
            manager.indexed = True
            manager.entities = __import__('pandas').DataFrame([{'title':'Course'}])
            manager.relationships = __import__('pandas').DataFrame([])
        manager._run_cli = fake_cli
        manager._load_index_tables = fake_load
        with patch.object(manager, '_write_provider_settings', wraps=manager._write_provider_settings) as settings_writer:
            assert manager.build_index({'Course': {'text': 'A sufficiently long curriculum source document for testing.'}})
            assert [c.args[0] for c in settings_writer.call_args_list] == ['openai', 'groq']
        assert manager.active_provider == 'groq'
        assert calls['count'] == 2

if __name__ == "__main__":
    test_gpt6_primary_config()
    test_groq_fallback_config()
    test_app_passes_gpt6_as_graphrag_primary()
    test_build_index_retries_groq_after_primary_failure()
    print("GraphRAG GPT-6 primary / Groq fallback checks passed.")
