import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_chunk(text: str, score: float = 0.8, **overrides) -> dict:
    """A search result shaped like vectorstore.load.search() returns."""
    chunk = {
        "score": score,
        "text": text,
        "title": "Master Circular on Protection of Policyholders' Interests",
        "reference_no": "IRDAI/PP&GR/CIR/MISC/117/9/2024",
        "section_label": "Clause 4.1",
        "page_numbers": [12],
        "category": "circulars",
        "binding_status": "binding",
        "date": "05-09-2024",
        "pdf_url": "https://irdai.gov.in/example.pdf",
        "doc_id": "abc123",
        "chunk_id": "abc123_c0001",
    }
    chunk.update(overrides)
    return chunk


@pytest.fixture
def fake_search(monkeypatch):
    """Replace the vector search with a canned result list; returns the list to fill."""
    import rag.retriever as retriever

    results: list[dict] = []
    calls: list[dict] = []

    def _search(query, top_k=5, category=None, binding_status=None, client=None, **_):
        calls.append({"query": query, "top_k": top_k, "category": category, "binding_status": binding_status})
        return results[:top_k]

    monkeypatch.setattr(retriever, "search", _search)
    monkeypatch.setattr(retriever, "get_shared_client", lambda: None)
    return results, calls
