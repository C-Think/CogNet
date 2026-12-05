"""Local OpenAI-compatible embeddings endpoint for Microsoft GraphRAG CLI.

The model runs locally through sentence-transformers. No external embedding API
or OpenAI embedding credits are used by this service.
"""
from __future__ import annotations

import argparse
import threading
from typing import List, Union

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="CogNet Local Embeddings", version="1.0.0")
_model = None
_model_name = "sentence-transformers/all-MiniLM-L6-v2"
_model_lock = threading.Lock()


class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: str | None = None
    encoding_format: str | None = "float"


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                except Exception as exc:
                    raise RuntimeError(
                        "sentence-transformers is required for local GraphRAG embeddings"
                    ) from exc
                _model = SentenceTransformer(_model_name, device="cpu")
    return _model


@app.get("/health")
def health():
    return {"status": "ok", "model": _model_name, "dimensions": 384}


@app.post("/v1/embeddings")
def embeddings(request: EmbeddingRequest):
    texts = [request.input] if isinstance(request.input, str) else request.input
    if not texts or any(not isinstance(item, str) for item in texts):
        raise HTTPException(status_code=400, detail="input must be a string or list of strings")
    try:
        model = _get_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local embedding error: {exc}") from exc

    data = [
        {"object": "embedding", "index": index, "embedding": vector.tolist()}
        for index, vector in enumerate(vectors)
    ]
    # LiteLLM's OpenAI-compatible embedding client expects the standard response.
    return {
        "object": "list",
        "data": data,
        "model": _model_name,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


def main():
    global _model_name
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    _model_name = args.model
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
