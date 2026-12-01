"""Dataset validation against assignment minimums and label integrity."""

from pathlib import Path

from src.data import load_corpus, load_documents, load_queries, validate_labels
from main import validate_dataset, MIN_DOCUMENTS, MIN_QUERIES, VALID_QUERY_TYPES


def test_corpus_meets_assignment_minimums():
    documents, queries = load_corpus()
    stats = validate_dataset(documents, queries)
    assert stats["n_documents"] >= MIN_DOCUMENTS
    assert stats["n_queries"] >= MIN_QUERIES
    assert set(stats["query_types"]) <= VALID_QUERY_TYPES


def test_document_ids_unique():
    documents = load_documents()
    ids = [d["id"] for d in documents]
    assert len(ids) == len(set(ids))


def test_relevance_labels_exist():
    documents, queries = load_corpus()
    validate_labels(documents, queries)
    known = {d["id"] for d in documents}
    for query in queries:
        assert query["relevant"]
        assert all(doc_id in known for doc_id in query["relevant"])


def test_json_files_are_the_project_dataset():
    root = Path(__file__).resolve().parents[1]
    assert (root / "data" / "documents.json").is_file()
    assert (root / "data" / "queries.json").is_file()
    documents = load_documents()
    queries = load_queries()
    assert documents[0]["id"] == "d01"
    assert queries[0]["id"] == "q01"
