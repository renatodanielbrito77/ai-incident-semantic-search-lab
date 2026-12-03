from dataclasses import dataclass

from qdrant_client import QdrantClient

from .config import Settings
from .index import read_manifest
from .ollama import OllamaEmbedder


@dataclass(frozen=True)
class Result:
    id: str
    service: str
    summary: str
    score: float


def search(
    settings: Settings,
    query: str,
    limit: int = 3,
    apply_threshold: bool = True,
) -> tuple[list[Result], float | None]:
    manifest = read_manifest(settings)
    embedder = OllamaEmbedder(settings.ollama_url, manifest["model"], manifest["dimension"])
    vector = embedder.embed([f"search_query: {query}"])[0]
    client = QdrantClient(url=settings.qdrant_url)
    response = client.query_points(collection_name=manifest["collection"], query=vector, limit=limit)
    results = [Result(point.payload["id"], point.payload["service"], point.payload["summary"], float(point.score)) for point in response.points]
    threshold = manifest.get("threshold")
    if apply_threshold and threshold is not None and (not results or results[0].score < float(threshold)):
        return [], float(threshold)
    return results, float(threshold) if threshold is not None else None
