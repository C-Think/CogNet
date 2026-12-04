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
        model_name: str = "gpt-4.1-mini",
        embedding_model: Optional[str] = None,
        log_callback=None,
    ):
        self.base_dir = Path(base_dir).resolve()
        self.root = self.base_dir / "graphrag_workspace"
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        self.api_key = (api_key or "").strip()
        self.model_name = (model_name or "gpt-4.1-mini").strip()
        self.embedding_model = embedding_model or os.environ.get(
            "GRAPHRAG_EMBEDDING_MODEL", "text-embedding-3-small"
        )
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
        env["GRAPHRAG_API_KEY"] = self.api_key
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

    def _ensure_workspace(self) -> None:
        if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
            raise GraphRAGError(
                "Microsoft GraphRAG currently documents Python 3.10–3.12. "
                f"The active interpreter is {sys.version.split()[0]}."
            )
        if not self.api_key:
            raise GraphRAGError("An OpenAI API key is required for GraphRAG indexing.")

        self.root.mkdir(parents=True, exist_ok=True)
        if not (self.root / "settings.yaml").exists():
            self._log("Initializing a new Microsoft GraphRAG workspace.")
            self._run_cli(
                [
                    "init",
                    "--root", str(self.root),
                    "--model", self.model_name,
                    "--embedding", self.embedding_model,
                ],
                timeout=300,
            )

        # GraphRAG loads GRAPHRAG_API_KEY from the workspace .env file.
        # This file is local and must not be committed to source control.
        env_file = self.root / ".env"
        env_file.write_text(f"GRAPHRAG_API_KEY={self.api_key}\n", encoding="utf-8")
        try:
            os.chmod(env_file, 0o600)
        except OSError:
            pass

        try:
            import yaml
        except ImportError as exc:
            raise GraphRAGError("PyYAML is required to configure GraphRAG.") from exc

        settings_path = self.root / "settings.yaml"
        settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        extract_cfg = settings.setdefault("extract_graph", {})
        extract_cfg["entity_types"] = EDUCATION_ENTITY_TYPES
        extract_cfg.setdefault("max_gleanings", 1)
        settings.setdefault("snapshots", {})["graphml"] = True
        settings_path.write_text(
            yaml.safe_dump(settings, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        self.input_dir.mkdir(parents=True, exist_ok=True)

        gitignore = self.root / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(
                ".env\ncache/\noutput/\ninput/\n*.log\n",
                encoding="utf-8",
            )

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
                "source_tier": str(item.get("source_tier", "unclassified_university_source")) if isinstance(item, dict) else "unclassified_university_source",
                "institution": str(item.get("institution", "Unknown institution")) if isinstance(item, dict) else "Unknown institution",
                "source_title": str(item.get("source_title", "")) if isinstance(item, dict) else "",
            }

        if not normalized_docs:
            raise GraphRAGError(
                "No source-backed course documents were collected. "
                "GraphRAG will not index semantic fallback descriptions as if they "
                "were verified curriculum evidence."
            )

        digest_payload = json.dumps(normalized_docs, sort_keys=True, ensure_ascii=False)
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
                f"Source priority tier: {item.get('source_tier', 'unclassified_university_source')}\n"
                f"Institution: {item.get('institution', 'Unknown institution')}\n"
                f"Source title: {item.get('source_title', '')}\n"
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
        expected = [
            self.output_dir / "entities.parquet",
            self.output_dir / "relationships.parquet",
        ]
        if not all(p.exists() for p in expected) or not self.indexed:
            if not all(p.exists() for p in expected):
                self._log("Building GraphRAG entity, relationship and community index.")
                self._run_cli(["index", "--root", str(self.root)], timeout=7200)
        self._load_index_tables()
        return True

    def _run_local_query(self, course: str) -> str:
        question = (
            f"For the university course '{course}', identify the curriculum-supported "
            "topics, concepts, skills, learning outcomes, prerequisites and their "
            "relationships. Restrict the answer to evidence in the indexed course "
            "documents. Distinguish explicit curriculum statements from inferred links."
        )
        try:
            return self._run_cli(
                ["query", "--root", str(self.root), "--method", "local", question],
                timeout=600,
            )
        except Exception as exc:
            self._log(f"Local GraphRAG query for '{course}' was unavailable: {exc}")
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

    def _match_graph_text_units(self, evidence_passages: List[Dict[str, Any]], limit: int = 24) -> List[Dict[str, Any]]:
        """Match source passages to GraphRAG chunks using token containment.

        GraphRAG chunks are commonly shorter than the source passage. Requiring the
        complete passage to occur inside one text unit loses valid matches. We instead
        compare normalized token sets and retain the best chunk when it substantially
        covers the smaller of the two text segments.
        """
        if self.text_units is None or self.text_units.empty or not evidence_passages:
            return []
        text_column = "text" if "text" in self.text_units.columns else None
        if not text_column:
            return []

        def tokens(value: str) -> set:
            return set(self._normalize(value).split())

        matches = []
        seen = set()
        for passage in evidence_passages:
            passage_text = str(passage.get("text", "") or "").strip()
            passage_tokens = tokens(passage_text)
            if len(passage_tokens) < 6:
                continue
            best = None
            best_score = 0.0
            for _, row in self.text_units.iterrows():
                unit_text = str(row.get(text_column, "") or "").strip()
                unit_tokens = tokens(unit_text)
                if len(unit_tokens) < 5:
                    continue
                intersection = len(passage_tokens & unit_tokens)
                containment = intersection / max(1, min(len(passage_tokens), len(unit_tokens)))
                union = len(passage_tokens | unit_tokens)
                jaccard = intersection / max(1, union)
                # A text unit may be a chunk inside a longer passage; containment
                # is therefore primary and Jaccard is a low-noise secondary check.
                score = 0.8 * containment + 0.2 * jaccard
                if containment >= 0.55 and jaccard >= 0.08 and score > best_score:
                    best_score = score
                    best = (row, unit_text, containment, jaccard)
            if best:
                row, unit_text, containment, jaccard = best
                unit_id = str(row.get("id", "") or "")
                identity = unit_id or hashlib.sha1(unit_text.encode("utf-8")).hexdigest()[:12]
                if identity in seen:
                    continue
                seen.add(identity)
                matches.append({
                    "text_unit_id": unit_id,
                    "text": unit_text[:2200],
                    "matched_page": passage.get("page"),
                    "passage_overlap": round(float(containment), 4),
                    "jaccard": round(float(jaccard), 4),
                })
                if len(matches) >= limit:
                    break
        return matches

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
                    "evidence_passages": list(item.get("evidence_passages", []) or []),
                    "institution": str(item.get("institution", "") or ""),
                    "source_title": str(item.get("source_title", "") or ""),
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

            source = source_map.get(str(course), {"text": "", "source_url": "", "evidence_passages": []})
            graph_text_units = self._match_graph_text_units(source.get("evidence_passages", []) or [])
            self._log(
                f"{course}: {len(source.get('evidence_passages', []) or [])} course-specific source passage(s); "
                f"{len(graph_text_units)} matching indexed GraphRAG text unit(s)."
            )
            results[str(course)] = {
                "course": str(course),
                "local_answer": local_answer,
                "seed_entities": seeds,
                "graph_entities": node_records[:18],
                "graph_relationships": selected_edges[:24],
                "curriculum_excerpt": source["text"][:7000],
                "evidence_passages": source.get("evidence_passages", [])[:24],
                "graph_text_units": graph_text_units,
                "source_url": source["source_url"],
                "institution": source.get("institution", ""),
                "source_title": source.get("source_title", ""),
                "source_backed": len(source["text"].strip()) >= 80 and bool(source.get("evidence_passages")),
                "source_document_available": len(source["text"].strip()) >= 80,
                "course_specific_evidence_count": len(source.get("evidence_passages", []) or []),
                "retrieval_engine": "Microsoft GraphRAG local search + indexed graph neighborhood + quote-validated source passages",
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
