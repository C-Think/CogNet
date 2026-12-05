# Model configuration audit and correction

The supplied `app (5).py` had a separate GraphRAG model default at the GraphRAGManager construction site:

```python
model_name=os.environ.get("GRAPHRAG_MODEL", "gpt-4.1-mini")
```

This could select GPT-4.1-mini for GraphRAG even while the main CogNet model used GPT-6 Luna. The corrected application passes the immutable `GRAPHRAG_PRIMARY_MODEL = "gpt-6-luna"` constant. `GraphRAGManager` rejects any other model identifier. The provider config is written as OpenAI-only and never reads Groq credentials.

The corrected GraphRAG embedding config identifies the local Sentence Transformers model and points to the localhost adapter. The previous `text-embedding-3-small` label has been removed from the runtime GraphRAG initialization/configuration path.

The Analytics screenshot showed GPT-4.1-mini spend of $9.75 and GPT-6 Luna spend of $0.78 for Dec 1–5. This is consistent with the legacy default being used, but model-level totals alone do not prove every GPT-4.1-mini request came from the GraphRAG code path.
