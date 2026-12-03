from incident_search.data import load_incidents
from incident_search.ollama import OllamaEmbedder
from incident_search.search import search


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


def test_search_can_return_raw_results_for_threshold_calibration(monkeypatch, tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        '{"model":"test","dimension":2,"collection":"incidents","threshold":0.9}\n',
        encoding="utf-8",
    )

    class FakeEmbedder:
        def __init__(self, *args):
            pass

        def embed(self, texts):
            return [[1.0, 0.0]]

    class Point:
        payload = {"id": "INC-001", "service": "payments-api", "summary": "Teste"}
        score = 0.5

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def query_points(self, **kwargs):
            return type("Response", (), {"points": [Point()]})()

    monkeypatch.setattr("incident_search.search.OllamaEmbedder", FakeEmbedder)
    monkeypatch.setattr("incident_search.search.QdrantClient", FakeClient)
    from incident_search.config import Settings

    settings = Settings(manifest_path=manifest)
    raw_results, threshold = search(settings, "consulta", apply_threshold=False)
    assert raw_results[0].id == "INC-001"
    assert threshold == 0.9
