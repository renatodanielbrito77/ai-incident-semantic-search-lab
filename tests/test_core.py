import json

from incident_search.data import load_incidents
from incident_search.ollama import OllamaEmbedder


def test_corpus_has_30_unique_incidents():
    incidents = load_incidents(__import__("pathlib").Path("data/incidents.jsonl"))
    assert len(incidents) == 30
    assert len({incident.id for incident in incidents}) == 30


def test_ollama_payload_uses_current_embed_endpoint(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[0.1, 0.2]]}

    def fake_post(url, **kwargs):
        captured.update(url=url, **kwargs)
        return Response()

    monkeypatch.setattr("httpx.post", fake_post)
    vectors = OllamaEmbedder("http://ollama", "nomic-embed-text-v2-moe", 2).embed(["x"])
    assert captured["url"] == "http://ollama/api/embed"
    assert captured["json"] == {"model": "nomic-embed-text-v2-moe", "input": ["x"], "dimensions": 2}
    assert vectors == [[0.1, 0.2]]
