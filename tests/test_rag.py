import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import rag.pipeline as pipeline
from rag.prompt_templates import SYSTEM_PROMPT, build_user_message
from rag.retriever import retrieve
from tests.conftest import make_chunk


# ---------------------------------------------------------------- retriever

def test_retrieve_drops_duplicate_passages(fake_search):
    results, _ = fake_search
    results += [
        make_chunk("Free look period is 30 days.", 0.9),
        make_chunk("Free  look period is 30 DAYS.", 0.88),   # same passage, different whitespace/case
        make_chunk("Grievances must be resolved in 14 days.", 0.7),
    ]
    out = retrieve("free look", top_k=5)
    assert [c["text"] for c in out] == ["Free look period is 30 days.", "Grievances must be resolved in 14 days."]


def test_retrieve_applies_min_score_and_top_k(fake_search):
    results, _ = fake_search
    results += [make_chunk(f"passage {i}", 0.9 - i * 0.1) for i in range(6)]
    out = retrieve("q", top_k=2, min_score=0.75)
    assert [c["text"] for c in out] == ["passage 0", "passage 1"]
    out = retrieve("q", top_k=10, min_score=0.65)
    assert len(out) == 3


def test_retrieve_overfetches_and_passes_filters(fake_search):
    _, calls = fake_search
    retrieve("q", top_k=4, category="circulars", binding_status="binding")
    assert calls[-1] == {"query": "q", "top_k": 12, "category": "circulars", "binding_status": "binding"}


# ---------------------------------------------------------------- prompts

def test_user_message_numbers_sources_and_includes_metadata():
    msg = build_user_message("What is the free look period?", [
        make_chunk("Free look period is 30 days."),
        make_chunk("Other text", title="Second Doc", page_numbers=[3, 4]),
    ])
    assert '<source id="1"' in msg and '<source id="2"' in msg
    assert 'date="05-09-2024"' in msg
    assert 'pages="3, 4"' in msg
    assert "Free look period is 30 days." in msg
    assert msg.rstrip().endswith("</question>")


def test_user_message_without_sources_says_so():
    assert "No relevant excerpts" in build_user_message("anything", [])


def test_system_prompt_is_static():
    # Must stay byte-identical across requests for prompt caching.
    assert "{" not in SYSTEM_PROMPT


# ---------------------------------------------------------------- pipeline

class FakeStream:
    def __init__(self, texts, stop_reason="end_turn"):
        self.text_stream = iter(texts)
        self._final = SimpleNamespace(
            stop_reason=stop_reason,
            model="claude-opus-5-5",
            usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0),
        )

    def get_final_message(self):
        return self._final


def fake_client(stream=None, exc=None, captured=None):
    @contextmanager
    def _stream(**kwargs):
        if captured is not None:
            captured.update(kwargs)
        if exc:
            raise exc
        yield stream

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=_stream)))


@pytest.fixture
def one_source(monkeypatch):
    # Pin the provider: tests must not depend on LLM_PROVIDER in the developer's .env.
    monkeypatch.setattr(pipeline.settings, "llm_provider", "anthropic")
    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **k: [make_chunk("Free look period is 30 days.")])


def test_stream_answer_event_order(monkeypatch, one_source):
    captured = {}
    monkeypatch.setattr(pipeline, "get_client", lambda: fake_client(FakeStream(["The period ", "is 30 days [1]."]), captured=captured))

    events = list(pipeline.stream_answer("free look?"))

    assert [e["type"] for e in events] == ["sources", "text", "text", "done"]
    assert events[0]["sources"][0]["id"] == 1
    assert "text" not in events[0]["sources"][0]  # full chunk text isn't sent to clients
    assert captured["fallbacks"] == "default"
    assert captured["system"][0]["text"] == SYSTEM_PROMPT


def test_answer_collects_text_and_sources(monkeypatch, one_source):
    monkeypatch.setattr(pipeline, "get_client", lambda: fake_client(FakeStream(["30 days [1]."])))
    result = pipeline.answer("free look?")
    assert result["answer"] == "30 days [1]."
    assert len(result["sources"]) == 1
    assert "error" not in result


def test_refusal_becomes_error_event(monkeypatch, one_source):
    monkeypatch.setattr(pipeline, "get_client", lambda: fake_client(FakeStream([], stop_reason="refusal")))
    events = list(pipeline.stream_answer("q"))
    assert events[-1]["type"] == "error"


def test_missing_credentials_becomes_error_event(monkeypatch, one_source):
    exc = TypeError('"Could not resolve authentication method. Expected one of api_key..."')
    monkeypatch.setattr(pipeline, "get_client", lambda: fake_client(exc=exc))
    events = list(pipeline.stream_answer("q"))
    assert events[-1] == {"type": "error", "message": "No Anthropic API key configured — set ANTHROPIC_API_KEY in .env."}


def test_unrelated_type_error_is_not_swallowed(monkeypatch, one_source):
    monkeypatch.setattr(pipeline, "get_client", lambda: fake_client(exc=TypeError("bug")))
    with pytest.raises(TypeError, match="bug"):
        list(pipeline.stream_answer("q"))


# ---------------------------------------------------------------- Ollama provider

class FakeOllamaResponse:
    def __init__(self, lines=(), status_code=200, body=None):
        self.status_code = status_code
        self._lines = [json.dumps(line) for line in lines]
        self._body = body or {}
        self.text = json.dumps(self._body)

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)

    def json(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def ollama_provider(monkeypatch):
    monkeypatch.setattr(pipeline.settings, "llm_provider", "ollama")
    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **k: [make_chunk("Free look period is 30 days.")])


def fake_post(monkeypatch, response=None, exc=None, captured=None):
    import rag.ollama_client as oc

    def _post(url, json=None, **kwargs):
        if captured is not None:
            captured.update({"url": url, "json": json})
        if exc:
            raise exc
        return response

    monkeypatch.setattr(oc.requests, "post", _post)


def test_ollama_streams_text_and_done(monkeypatch, ollama_provider):
    captured = {}
    fake_post(monkeypatch, FakeOllamaResponse([
        {"message": {"content": "30 days "}, "done": False},
        {"message": {"content": "[1]."}, "done": False},
        {"message": {"content": ""}, "done": True, "done_reason": "stop",
         "model": "gemma3:4b", "prompt_eval_count": 900, "eval_count": 12},
    ]), captured=captured)

    events = list(pipeline.stream_answer("free look?"))

    assert [e["type"] for e in events] == ["sources", "text", "text", "done"]
    assert "".join(e["text"] for e in events if e["type"] == "text") == "30 days [1]."
    assert events[-1]["usage"] == {"input_tokens": 900, "output_tokens": 12}
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["options"]["num_ctx"] == pipeline.settings.ollama_num_ctx  # never Ollama's small default
    assert captured["json"]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}


def test_ollama_not_running_becomes_error_event(monkeypatch, ollama_provider):
    import requests
    fake_post(monkeypatch, exc=requests.ConnectionError())
    events = list(pipeline.stream_answer("q"))
    assert events[-1]["type"] == "error" and "isn't running" in events[-1]["message"]


def test_ollama_missing_model_says_how_to_pull(monkeypatch, ollama_provider):
    fake_post(monkeypatch, FakeOllamaResponse(status_code=404, body={"error": "model 'gemma3:4b' not found"}))
    events = list(pipeline.stream_answer("q"))
    assert events[-1]["type"] == "error" and "ollama pull" in events[-1]["message"]


def test_unknown_provider_is_reported(monkeypatch):
    monkeypatch.setattr(pipeline.settings, "llm_provider", "openai")
    events = list(pipeline.stream_answer("q"))
    assert events == [{"type": "error", "message": "Unknown LLM_PROVIDER 'openai' — use anthropic or ollama."}]
