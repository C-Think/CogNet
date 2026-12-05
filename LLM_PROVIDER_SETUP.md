# CogNet LLM provider and Prompt Guard configuration

## Chat model routing

- Primary reasoning model: `gpt-6-luna` through OpenAI (`OPENAI_API_KEY`).
- Fallback reasoning model: `openai/gpt-oss-120b` through Groq (`GROQ_API_KEY`). This is configurable using `GROQ_MODEL`.
- The fallback is invoked automatically by LangChain only when the primary invocation raises an exception.
- GPT-6 Luna is constructed without a custom `temperature` argument. This resolves the deployed HTTP 400 error where the API rejected `temperature=0.2`.

## Prompt-injection security

- Security classifier: `meta-llama/llama-prompt-guard-2-86m` through the Groq API.
- Configure it with `PROMPT_GUARD_MODEL` and the same `GROQ_API_KEY`.
- The classifier is not a reasoning/chat fallback. Groq may expose its result as a numeric malicious/jailbreak probability (0 to 1), rather than a literal `BENIGN` / `MALICIOUS` label. CogNet accepts either representation.
- The default numeric decision threshold is `0.5`; scores at or above the threshold are treated as malicious. You can override it with `PROMPT_GUARD_MALICIOUS_THRESHOLD` in Streamlit Secrets. This is an operational threshold, not a universal guarantee; tune it using benign and attack examples from your application.
- CogNet screens the submitted university/course context and retrieved curriculum passages before they are placed in an instruction-bearing topic-extraction prompt.
- Retrieved passages are combined and split into conservative segments below the model's 512-token context limit. If a malicious segment is detected, the retrieved passage bundle is withheld from the topic-extraction LLM and the event is added to the reasoning diagnostics.
- If the Prompt Guard API is temporarily unavailable, CogNet records a warning and continues (fail-open) so an outage does not silently erase curriculum evidence. For a strict fail-closed deployment, change this policy deliberately and test its effect on availability.
- Prompt Guard is an additional layer, not a guarantee against every attack. Continue treating retrieved content as untrusted data, preserve source citations, and keep system instructions separate from retrieved text.

## Local embeddings

Chroma uses `sentence-transformers/all-MiniLM-L6-v2` through `HuggingFaceEmbeddings`. The model is downloaded on first startup and cached by the runtime. This removes the separate OpenAI embedding charge for the application's local PDF/Chroma retrieval.

## Important GraphRAG distinction

The current `cognet_graphrag.py` invokes Microsoft's GraphRAG CLI with its own OpenAI API key/model configuration. The GPT-6/Groq fallback wrapper above applies to the main LangChain chat pipeline; it does not transparently replace GraphRAG's internal indexing and embedding calls. GraphRAG may therefore still require usable OpenAI API access. If that access is unavailable, the app's existing error handling reports GraphRAG as unavailable and preserves evidence-status warnings rather than pretending that indexing succeeded.

## Streamlit Cloud Secrets

```toml
OPENAI_API_KEY = "your-openai-key"
OPENAI_MODEL = "gpt-6-luna"
GROQ_API_KEY = "your-groq-key"
GROQ_MODEL = "openai/gpt-oss-120b"
PROMPT_GUARD_MODEL = "meta-llama/llama-prompt-guard-2-86m"
PROMPT_GUARD_MALICIOUS_THRESHOLD = "0.5"
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

Do not commit real keys to GitHub. Rotate any key previously pasted into a chat or committed to a repository.
