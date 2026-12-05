"""Regression tests: Microsoft GraphRAG must use GPT-6 Luna only."""
import tempfile
from pathlib import Path
import yaml
from cognet_graphrag import GraphRAGManager, GraphRAGError


def _manager(tmp, key="openai-primary-test-key"):
    manager = GraphRAGManager(
        tmp, api_key=key, model_name="gpt-6-luna",
        local_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    manager.root.mkdir(parents=True)
    manager.embedding_api_base = "http://127.0.0.1:8765/v1"
    (manager.root / "settings.yaml").write_text(
        "completion_models: {}\nembedding_models: {}\nextract_graph:\n  completion_model_id: old\nembed_text:\n  embedding_model_id: old\n",
        encoding="utf-8")
    return manager


def test_openai_only_config_and_retry_validation():
    with tempfile.TemporaryDirectory() as tmp:
        manager = _manager(tmp)
        manager._write_provider_settings()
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
        assert "GROQ_API_KEY" not in env_text
        assert manager.active_provider == "openai"


def test_missing_openai_key_fails_closed():
    with tempfile.TemporaryDirectory() as tmp:
        manager = _manager(tmp, key="")
        try:
            manager._write_provider_settings()
        except GraphRAGError as exc:
            assert "OPENAI_API_KEY is required" in str(exc)
        else:
            raise AssertionError("GraphRAG must not switch to Groq when OpenAI key is absent")


def test_app_does_not_pass_groq_to_graphrag():
    app = Path(__file__).with_name("app.py").read_text(encoding="utf-8")
    assert "model_name=get_model_name() or DEFAULT_MODEL" in app
    assert "groq_api_key=" not in app
    assert "groq_model=" not in app


def test_build_index_does_not_retry_with_groq():
    with tempfile.TemporaryDirectory() as tmp:
        manager = _manager(tmp)
        manager._ensure_workspace = lambda: None
        def write_docs(_docs):
            (manager.root / ".cognet_source_hash").write_text("test-hash")
            manager.index_hash = "test-hash"
            return "test-hash"
        manager._write_input_documents = write_docs
        calls = {"count": 0}
        def fail_cli(args, timeout=3600):
            calls["count"] += 1
            raise GraphRAGError("simulated OpenAI quota exhaustion")
        manager._run_cli = fail_cli
        try:
            manager.build_index({"Course": {"text": "A sufficiently long curriculum source document for testing."}})
        except GraphRAGError as exc:
            assert "No Groq fallback was attempted" in str(exc)
            assert "billing/spend limit" in str(exc)
        else:
            raise AssertionError("Expected explicit OpenAI-only indexing failure")
        assert calls["count"] == 1
        assert manager.active_provider == "openai"


if __name__ == "__main__":
    test_openai_only_config_and_retry_validation()
    test_missing_openai_key_fails_closed()
    test_app_does_not_pass_groq_to_graphrag()
    test_build_index_does_not_retry_with_groq()
    print("GraphRAG GPT-6 Luna-only regression checks passed.")
