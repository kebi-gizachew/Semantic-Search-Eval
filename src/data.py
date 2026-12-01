"""Load the assignment corpus and check that relevance labels point at real documents."""

from __future__ import annotations

import json
from pathlib import Path


def repo_root() -> Path:
    # src/data.py -> src -> repo root. pathlib works the same on Windows and Unix.
    return Path(__file__).resolve().parents[1]


def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def document_text(doc: dict) -> str:
    """Text both engines index. Title is included because queries often name the concept."""
    return f"{doc['title']}. {doc['text']}"


def load_documents(path: Path | None = None) -> list[dict]:
    path = path or (repo_root() / "data" / "documents.json")
    docs = load_json(path)
    if not isinstance(docs, list) or not docs:
        raise ValueError(f"Expected a non-empty document list in {path}")
    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document ids found")
    return docs


def load_queries(path: Path | None = None) -> list[dict]:
    path = path or (repo_root() / "data" / "queries.json")
    queries = load_json(path)
    if not isinstance(queries, list) or not queries:
        raise ValueError(f"Expected a non-empty query list in {path}")
    return queries


def validate_labels(documents: list[dict], queries: list[dict]) -> None:
    """Every relevant id must exist. We do not silently drop unknown labels."""
    known = {d["id"] for d in documents}
    for q in queries:
        relevant = q.get("relevant") or []
        if not relevant:
            raise ValueError(f"{q.get('id')} has no relevant documents")
        missing = [doc_id for doc_id in relevant if doc_id not in known]
        if missing:
            raise ValueError(f"{q['id']} points at unknown document ids: {missing}")


def load_corpus(
    documents_path: Path | None = None, queries_path: Path | None = None
) -> tuple[list[dict], list[dict]]:
    documents = load_documents(documents_path)
    queries = load_queries(queries_path)
    validate_labels(documents, queries)
    return documents, queries
