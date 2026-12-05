"""
CogNet GraphRAG integration.

Uses Microsoft's official GraphRAG indexing/query pipeline for curriculum
documents. NetworkX is retained only as the in-memory graph/visualization
backend; it is not presented as the retrieval engine.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import socket
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import pandas as pd


EDUCATION_ENTITY_TYPES = [
    "COURSE",
    "TOPIC",
    "LEARNING_OUTCOME",
    "CONCEPT",
    "SKILL",
    "PREREQUISITE",
    "ASSESSMENT",
    "LEARNING_ACTIVITY",
    "EDUCATIONAL_RESOURCE",
    "COGNITIVE_CONCEPT",
    "SOFTWARE_TOOL",
    "ORGANIZATION",
]


class GraphRAGError(RuntimeError):
    """Raised when official GraphRAG indexing or retrieval cannot run."""


class GraphRAGManager:
    """Manage a local Microsoft GraphRAG workspace for CogNet course sources."""

    def __init__(
        self,
        base_dir: str | Path,
        api_key: str,
        model_name: str = "gpt-6-luna",
        embedding_model: Optional[str] = None,
        log_callback=None,
        local_embedding_model: Optional[str] = None,
    ):
        self.base_dir = Path(base_dir).resolve()
        self.root = self.base_dir / "graphrag_workspace"
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        # GraphRAG is deliberately GPT-6 Luna / OpenAI-only. Groq remains
        # available to CogNet's separate reasoning layer, never to this index.
        self.api_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        requested_model = (model_name or "gpt-6-luna").strip()
        if requested_model != "gpt-6-luna":
            raise GraphRAGError(
                "GraphRAG model override rejected. Microsoft GraphRAG is locked to gpt-6-luna."
            )
        self.model_name = "gpt-6-luna"
        self.active_provider = "openai"
        self.embedding_model = local_embedding_model or os.environ.get(
            "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.embedding_api_base: Optional[str] = None
        self.log_callback = log_callback
        self.logs: List[str] = []
        self.graph = nx.Graph()
        self.entities = pd.DataFrame()
        self.relationships = pd.DataFrame()
        self.text_units = pd.DataFrame()
        self.indexed = False
        self.index_hash: Optional[str] = None
        self.course_retrieval: Dict[str, Dict[str, Any]] = {}

    def _log(self, message: str) -> None:
        self.logs.append(message)
        if self.log_callback:
            self.log_callback(message)

    @staticmethod
    def _slug(value: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_").lower()
        return slug[:70] or "course"

    @staticmethod
    def _normalize(value: Any) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

    def _cli(self) -> str:
        exe = shutil.which("graphrag")
        if not exe:
            raise GraphRAGError(
                "The GraphRAG command was not found. Install dependencies with "
                "`pip install -r requirements.txt` in the active Python environment."
            )
        return exe

    def _run_cli(self, args: List[str], timeout: int = 3600) -> str:
        env = os.environ.copy()
        env.pop("GRAPHRAG_API_KEY", None)
        if self.api_key:
            env["OPENAI_API_KEY"] = self.api_key
        if self.embedding_api_base:
            env["COGNET_LOCAL_EMBEDDING_API_BASE"] = self.embedding_api_base
        command = [self._cli(), *args]
        self._log("Running GraphRAG command: " + " ".join(command[:3]) + " ...")
        try:
            result = subprocess.run(
                command,
                cwd=str(self.base_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GraphRAGError(
                f"GraphRAG command timed out after {timeout} seconds."
            ) from exc
        output = "\n".join(x for x in [result.stdout, result.stderr] if x).strip()
        if result.returncode != 0:
            raise GraphRAGError(
                f"GraphRAG command failed (exit {result.returncode}). "
                f"Details: {output[-2500:]}"
            )
        if output:
            self._log(output[-1800:])
        return output

    def _start_local_embedding_server(self) -> str:
        """Start a localhost OpenAI-compatible embeddings endpoint for GraphRAG CLI.

        GraphRAG's CLI cannot directly consume CogNet's in-process LangChain
        embedding object. This adapter exposes the same local Sentence
        Transformers model through the OpenAI embeddings HTTP contract.
        """
        server_script = self.base_dir / "cognet_local_embeddings_api.py"
        if not server_script.exists():
            raise GraphRAGError(
                "Local GraphRAG embedding adapter is missing: " + str(server_script)
            )
        # Reuse an already-running adapter if Streamlit reruns the script.
        configured_port = int(os.environ.get("COGNET_EMBEDDING_PORT", "8765"))
        ports = [configured_port] + [p for p in range(configured_port + 1, configured_port + 6)]
        selected = None
        for port in ports:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                    if payload.get("status") == "ok":
                        selected = port
                        break
            except Exception:
                pass
        if selected is None:
            for port in ports:
                sock = socket.socket()
                try:
                    sock.bind(("127.0.0.1", port))
                    selected = port
                    sock.close()
                    break
                except OSError:
                    sock.close()
            if selected is None:
                raise GraphRAGError("Could not find a free localhost port for local embeddings.")
            log_path = self.root / "local_embeddings_server.log"
            with open(log_path, "a", encoding="utf-8") as log_handle:
                subprocess.Popen(
                    [sys.executable, str(server_script), "--host", "127.0.0.1", "--port", str(selected),
                     "--model", self.embedding_model],
                    cwd=str(self.base_dir), stdout=log_handle, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, close_fds=True,
                )
            deadline = time.time() + 180
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{selected}/health", timeout=2) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                        if payload.get("status") == "ok":
                            break
                except Exception:
                    time.sleep(1)
            else:
                tail = ""
                try:
                    tail = log_path.read_text(encoding="utf-8")[-1800:]
                except Exception:
                    pass
                raise GraphRAGError("Local embedding adapter did not start. " + tail)
        self.embedding_api_base = f"http://127.0.0.1:{selected}/v1"
        self._log(f"GraphRAG embeddings use local model {self.embedding_model} at localhost:{selected}.")
        return self.embedding_api_base

    def _write_provider_settings(self) -> None:
        """Configure Microsoft GraphRAG with GPT-6 Luna and local embeddings only."""
        try:
            import yaml
        except ImportError as exc:
            raise GraphRAGError("PyYAML is required to configure GraphRAG.") from exc
        if not self.api_key:
            raise GraphRAGError("OPENAI_API_KEY is required. GraphRAG is GPT-6 Luna-only; no provider fallback is configured.")
        settings_path = self.root / "settings.yaml"
        settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
        settings = settings or {}
        completion = {
            "type": "litellm",
            "model_provider": "openai",
            "model": self.model_name,
            "auth_method": "api_key",
            "api_key": "${OPENAI_API_KEY}",
            # GraphRAG's exponential-backoff validator requires max_retries > 1.
            "retry": {"type": "exponential_backoff", "max_retries": 2, "base_delay": 2.0},
        }
        settings["completion_models"] = {"default_completion_model": completion}
        settings["embedding_models"] = {
            "default_embedding_model": {
                "type": "litellm", "model_provider": "openai",
                "model": self.embedding_model, "auth_method": "api_key",
                "api_key": "cognet-local-embedding", "api_base": self.embedding_api_base,
                "dimensions": 384,
            }
        }

        def update_refs(node):
            if isinstance(node, dict):
                for key, value in list(node.items()):
                    if key == "completion_model_id":
                        node[key] = "default_completion_model"
                    elif key == "embedding_model_id":
                        node[key] = "default_embedding_model"
                    else:
                        update_refs(value)
            elif isinstance(node, list):
                for value in node:
                    update_refs(value)
        update_refs(settings)
        settings.setdefault("extract_graph", {})["entity_types"] = EDUCATION_ENTITY_TYPES
        settings["extract_graph"].setdefault("max_gleanings", 1)
        settings.setdefault("snapshots", {})["graphml"] = True
        settings_path.write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding="utf-8")

        # Keep only the OpenAI credential in the GraphRAG workspace environment.
        env_file = self.root / ".env"
        env_file.write_text(f"OPENAI_API_KEY={self.api_key}\n", encoding="utf-8")
        try:
            os.chmod(env_file, 0o600)
        except OSError:
            pass
        self.active_provider = "openai"
        self._log(f"GraphRAG completion provider locked to openai / {self.model_name}; embeddings: local {self.embedding_model}.")

    def _ensure_workspace(self) -> None:
        if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
            raise GraphRAGError(
                "Microsoft GraphRAG currently documents Python 3.10–3.12. "
                f"The active interpreter is {sys.version.split()[0]}."
            )
        if not self.api_key:
            raise GraphRAGError("OPENAI_API_KEY is required. GraphRAG is GPT-6 Luna-only; Groq is not used for indexing or querying.")
        self.root.mkdir(parents=True, exist_ok=True)
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self._start_local_embedding_server()

        # Initialize the workspace structure only once. The init command may
        # create an OpenAI-oriented template, but no index/completion request is
        # made by init; provider settings are immediately replaced below.
        if not (self.root / "settings.yaml").exists():
            self._log("Creating GraphRAG workspace template before applying GPT-6 Luna/local providers.")
            self._run_cli(["init", "--root", str(self.root), "--model", self.model_name,
                           "--embedding", self.embedding_model], timeout=300)
        self._write_provider_settings()

        gitignore = self.root / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(".env\ncache/\noutput/\ninput/\n*.log\n", encoding="utf-8")

    def _write_input_documents(self, course_documents: Dict[str, Any]) -> str:
        normalized_docs: Dict[str, Dict[str, str]] = {}
        for course, item in (course_documents or {}).items():
            if isinstance(item, dict):
                content = str(item.get("text", "") or "").strip()
                source_url = str(item.get("source_url", "") or "").strip()
            else:
                content = str(item or "").strip()
                source_url = ""
            if len(content) < 80:
                continue
            normalized_docs[str(course)] = {
                "text": content,
                "source_url": source_url,
            }

        if not normalized_docs:
            raise GraphRAGError(
                "No source-backed course documents were collected. "
                "GraphRAG will not index semantic fallback descriptions as if they "
                "were verified curriculum evidence."
            )

        digest_payload = json.dumps(
            {
                "documents": normalized_docs,
                "graphrag_primary_provider": "openai",
                "graphrag_primary_model": self.model_name,
                "graphrag_provider": "openai-only",
                "graphrag_primary_model": self.model_name,
                "graphrag_embedding_model": self.embedding_model,
                "cognet_graphrag_provider_config_version": 5,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()
        self.index_hash = digest

        manifest_path = self.root / ".cognet_source_hash"
        existing_hash = manifest_path.read_text(encoding="utf-8").strip() if manifest_path.exists() else ""
        expected_outputs = [
            self.output_dir / "entities.parquet",
            self.output_dir / "relationships.parquet",
        ]

        if existing_hash == digest and all(p.exists() for p in expected_outputs):
            self._log("Curriculum source hash unchanged; reusing the existing GraphRAG index.")
            return digest

        # Invalidate the old generated index when the curriculum corpus changes.
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir, ignore_errors=True)

        # The workspace input directory is owned by this module.
        for old_file in self.input_dir.glob("*.txt"):
            old_file.unlink()

        for course, item in normalized_docs.items():
            filename = self._slug(course) + ".txt"
            content = (
                f"Course: {course}\n"
                f"Source URL: {item['source_url'] or 'Not provided'}\n"
                f"Document type: university curriculum / course outline\n\n"
                f"{item['text']}\n"
            )
            (self.input_dir / filename).write_text(content, encoding="utf-8")

        manifest_path.write_text(digest, encoding="utf-8")
        self._log(
            f"Prepared {len(normalized_docs)} source-backed curriculum documents "
            "for GraphRAG indexing."
        )
        return digest

    def _load_index_tables(self) -> None:
        required = {
            "entities": self.output_dir / "entities.parquet",
            "relationships": self.output_dir / "relationships.parquet",
        }
        missing = [str(path) for path in required.values() if not path.exists()]
        if missing:
            raise GraphRAGError(
                "GraphRAG indexing finished without the expected graph tables: "
                + ", ".join(missing)
            )

        self.entities = pd.read_parquet(required["entities"])
        self.relationships = pd.read_parquet(required["relationships"])
        if self.entities.empty:
            raise GraphRAGError(
                f"GraphRAG produced an empty entities.parquet table using {self.active_provider}. "
                "Check provider structured-output support, model limits, and the GraphRAG index log."
            )
        text_path = self.output_dir / "text_units.parquet"
        if text_path.exists():
            self.text_units = pd.read_parquet(text_path)

        self.graph = nx.Graph()
        for _, row in self.entities.iterrows():
            title = str(row.get("title", "") or "").strip()
            if not title:
                continue
            self.graph.add_node(
                title,
                entity_type=str(row.get("type", "ENTITY") or "ENTITY"),
                description=str(row.get("description", "") or ""),
                degree=float(row.get("degree", 0) or 0),
                graph_rag_id=str(row.get("id", "") or ""),
            )

        for _, row in self.relationships.iterrows():
            source = str(row.get("source", "") or "").strip()
            target = str(row.get("target", "") or "").strip()
            if not source or not target:
                continue
            if source not in self.graph:
                self.graph.add_node(source, entity_type="ENTITY", description="")
            if target not in self.graph:
                self.graph.add_node(target, entity_type="ENTITY", description="")
            try:
                weight = float(row.get("weight", 1.0) or 1.0)
            except (TypeError, ValueError):
                weight = 1.0
            self.graph.add_edge(
                source,
                target,
                weight=max(0.0, weight),
                description=str(row.get("description", "") or ""),
                graph_rag_id=str(row.get("id", "") or ""),
            )
        if self.graph.number_of_nodes() == 0:
            raise GraphRAGError("GraphRAG entity table loaded but contained no usable entity titles.")
        self.indexed = True
        self._log(
            f"Loaded GraphRAG index: {self.graph.number_of_nodes()} entities and "
            f"{self.graph.number_of_edges()} relationships."
        )

    def build_index(self, course_documents: Dict[str, Any]) -> bool:
        self._ensure_workspace()
        self._write_input_documents(course_documents)

        manifest_path = self.root / ".cognet_source_hash"
        current_hash = manifest_path.read_text(encoding="utf-8").strip()
        failure_path = self.root / ".cognet_graphrag_failure.json"
        expected = [self.output_dir / "entities.parquet", self.output_dir / "relationships.parquet"]
        if all(p.exists() for p in expected):
            try:
                self._load_index_tables()
                self._log("Existing GraphRAG index validated and reused.")
                return True
            except Exception as exc:
                self._log(f"Existing GraphRAG index failed validation; rebuilding: {exc}")
                shutil.rmtree(self.output_dir, ignore_errors=True)

        # Avoid repeatedly spending API credits on the same failed curriculum
        # corpus every time a student report is generated. A new corpus hash
        # bypasses this guard; an operator can also remove the marker manually.
        if failure_path.exists():
            try:
                failure = json.loads(failure_path.read_text(encoding="utf-8"))
                failed_hash = str(failure.get("source_hash", ""))
                failed_at = float(failure.get("failed_at", 0) or 0)
                cooldown_seconds = 6 * 60 * 60
                if failed_hash == current_hash and time.time() - failed_at < cooldown_seconds:
                    remaining = max(1, int(cooldown_seconds - (time.time() - failed_at)))
                    raise GraphRAGError(
                        "GraphRAG indexing was recently unsuccessful for this unchanged curriculum. "
                        f"Automatic re-indexing is paused for {remaining // 60} more minute(s) to protect API credits. "
                        f"After correcting the cause, remove {failure_path.name} from graphrag_workspace to retry immediately. "
                        f"Previous error: {str(failure.get('error', 'not recorded'))[:500]}"
                    )
            except GraphRAGError:
                raise
            except Exception:
                # A malformed marker must not permanently block indexing.
                pass

        self._write_provider_settings()
        self._log("Starting Microsoft GraphRAG indexing with GPT-6 Luna (OpenAI-only; Groq disabled for GraphRAG).")
        shutil.rmtree(self.output_dir, ignore_errors=True)
        try:
            self._run_cli(["index", "--root", str(self.root)], timeout=7200)
            self._load_index_tables()
            manifest_path.write_text(current_hash, encoding="utf-8")
            failure_path.unlink(missing_ok=True)
            self._log(f"GraphRAG indexing succeeded using GPT-6 Luna ({self.model_name}).")
            return True
        except Exception as exc:
            shutil.rmtree(self.output_dir, ignore_errors=True)
            message = f"GPT-6 Luna GraphRAG indexing failed: {type(exc).__name__}: {exc}"
            try:
                failure_path.write_text(json.dumps({
                    "source_hash": current_hash,
                    "failed_at": time.time(),
                    "error": message[:2000],
                    "model": self.model_name,
                }, indent=2), encoding="utf-8")
            except Exception:
                pass
            self._log(message)
            if any(token in str(exc).lower() for token in ("spend limit", "billing", "insufficient_quota", "quota")):
                raise GraphRAGError(message + "\nOpenAI API billing/spend limit must be resolved before GraphRAG can index. No Groq fallback was attempted.") from exc
            raise GraphRAGError(message + "\nGraphRAG is configured OpenAI-only; no Groq fallback was attempted.") from exc

    def _run_local_query(self, course: str) -> str:
        question = (
            f"For the university course '{course}', identify the curriculum-supported "
            "topics, concepts, skills, learning outcomes, prerequisites and their "
            "relationships. Restrict the answer to evidence in the indexed course "
            "documents. Distinguish explicit curriculum statements from inferred links."
        )
        args = ["query", "--root", str(self.root), "--method", "local", question]
        try:
            self._write_provider_settings()
            self._log(f"GraphRAG query using GPT-6 Luna for '{course}'.")
            return self._run_cli(args, timeout=600)
        except Exception as exc:
            self._log(f"GPT-6 Luna GraphRAG query failed for '{course}': {exc}. No Groq fallback was attempted.")
            return ""

    def _course_seed_entities(self, course: str) -> List[str]:
        course_norm = self._normalize(course)
        course_tokens = set(course_norm.split())
        scored = []
        for node, data in self.graph.nodes(data=True):
            title_norm = self._normalize(node)
            desc_norm = self._normalize(data.get("description", ""))
            node_tokens = set(title_norm.split())
            overlap = len(course_tokens & node_tokens) / max(1, len(course_tokens))
            exactish = 1.0 if title_norm == course_norm else 0.0
            contains = 0.8 if course_norm and course_norm in title_norm else 0.0
            desc_match = 0.35 if course_norm and course_norm in desc_norm else 0.0
            type_match = 0.2 if "course" in str(data.get("entity_type", "")).lower() else 0.0
            score = max(exactish, contains, overlap * 0.65, desc_match) + type_match
            if score >= 0.35:
                scored.append((score, node))
        scored.sort(reverse=True)
        return [node for _, node in scored[:5]]

    def retrieve_for_courses(
        self,
        courses: List[str],
        course_documents: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self.indexed:
            raise GraphRAGError("GraphRAG index has not been built.")

        source_map = {}
        for course, item in (course_documents or {}).items():
            if isinstance(item, dict):
                source_map[str(course)] = {
                    "text": str(item.get("text", "") or ""),
                    "source_url": str(item.get("source_url", "") or ""),
                }
            else:
                source_map[str(course)] = {"text": str(item or ""), "source_url": ""}

        results: Dict[str, Any] = {}
        max_degree = max(
            [float(self.graph.nodes[n].get("degree", 0) or 0) for n in self.graph.nodes]
            or [1.0]
        )
        for course in courses:
            local_answer = self._run_local_query(course)
            seeds = self._course_seed_entities(course)
            selected_nodes = set(seeds)
            selected_edges = []

            for seed in seeds:
                for neighbor in self.graph.neighbors(seed):
                    selected_nodes.add(neighbor)
                    edge = self.graph.get_edge_data(seed, neighbor) or {}
                    selected_edges.append({
                        "source": seed,
                        "target": neighbor,
                        "description": edge.get("description", ""),
                        "weight": float(edge.get("weight", 1.0) or 1.0),
                    })

            node_records = []
            for node in selected_nodes:
                data = self.graph.nodes[node]
                degree = float(data.get("degree", self.graph.degree(node)) or 0)
                support = math.log1p(max(0.0, degree)) / math.log1p(max(1.0, max_degree))
                node_records.append({
                    "title": node,
                    "type": data.get("entity_type", "ENTITY"),
                    "description": data.get("description", ""),
                    "degree": degree,
                    "graph_support": max(0.0, min(1.0, support)),
                })
            node_records.sort(
                key=lambda x: (x["graph_support"], len(x["description"])),
                reverse=True,
            )

            raw_source = (course_documents or {}).get(str(course), {})
            if not isinstance(raw_source, dict):
                raw_source = {"text": str(raw_source or "")}
            source = source_map.get(str(course), {"text": "", "source_url": ""})
            # Preserve the exact page-addressable evidence passages built during
            # source ingestion. Without this hand-off the topic extractor receives
            # graph entities but no verifiable original curriculum quotations.
            evidence_passages = list(raw_source.get("evidence_passages", []) or [])
            results[str(course)] = {
                "course": str(course),
                "local_answer": local_answer,
                "seed_entities": seeds,
                "graph_entities": node_records[:18],
                "graph_relationships": selected_edges[:24],
                "graph_text_units": [],
                "curriculum_excerpt": source["text"][:7000],
                "evidence_passages": evidence_passages,
                "course_specific_evidence_count": len(evidence_passages),
                "source_url": source["source_url"],
                "institution": raw_source.get("institution", ""),
                "source_title": raw_source.get("source_title", ""),
                "source_backed": len(source["text"].strip()) >= 80,
                "retrieval_engine": "Microsoft GraphRAG local search + indexed graph neighborhood + original source passages",
            }

        self.course_retrieval = results
        return {
            "indexed": True,
            "index_hash": self.index_hash,
            "entity_count": self.graph.number_of_nodes(),
            "relationship_count": self.graph.number_of_edges(),
            "courses": results,
            "logs": list(self.logs),
        }
