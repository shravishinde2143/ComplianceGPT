import json

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from tests.conftest import make_chunk


@pytest.fixture
def client(fake_search):
    # Not used as a context manager, so the lifespan (model load) doesn't run.
    return TestClient(api_main.app)


def test_search_returns_numbered_results(client, fake_search):
    results, _ = fake_search
    results.append(make_chunk("Free look period is 30 days."))
    body = client.post("/search", json={"query": "free look"}).json()
    assert body["results"][0]["id"] == 1
    assert body["results"][0]["title"].startswith("Master Circular")


def test_unknown_category_is_rejected(client):
    r = client.post("/search", json={"query": "free look", "category": "not-a-category"})
    assert r.status_code == 400


def test_binding_only_maps_to_filter(client, fake_search):
    _, calls = fake_search
    client.post("/search", json={"query": "free look", "binding_only": True})
    assert calls[-1]["binding_status"] == "binding"


def test_short_question_is_rejected(client):
    assert client.post("/query", json={"question": "a"}).status_code == 422


def test_query_stream_is_ndjson(client, monkeypatch):
    events = [{"type": "sources", "sources": []}, {"type": "text", "text": "hi"}, {"type": "done"}]
    monkeypatch.setattr(api_main, "stream_answer", lambda *a, **k: iter(events))
    r = client.post("/query/stream", json={"question": "what is free look?"})
    assert r.headers["content-type"].startswith("application/x-ndjson")
    assert [json.loads(line) for line in r.text.splitlines()] == events


def test_query_error_maps_to_502(client, monkeypatch):
    monkeypatch.setattr(api_main, "answer", lambda *a, **k: {"answer": "", "sources": [], "error": "no key"})
    r = client.post("/query", json={"question": "what is free look?"})
    assert r.status_code == 502 and r.json()["detail"] == "no key"
