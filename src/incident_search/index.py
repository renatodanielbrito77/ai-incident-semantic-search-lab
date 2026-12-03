from datetime import datetime, timezone
import json
from pathlib import Path

from qdrant_client import QdrantClient, models

from .config import Settings
from .data import Incident, corpus_sha256, load_incidents
from .ollama import OllamaEmbedder


def document_text(incident: Incident) -> str:
    return f"search_document: {incident.document}"


def build_index(settings: Settings, dimension: int | None = None) -> dict:
    incidents = load_incidents(settings.corpus_path)
    embedder = OllamaEmbedder(settings.ollama_url, settings.ollama_model, dimension)
    vectors = embedder.embed([document_text(incident) for incident in incidents])
    actual_dimension = len(vectors[0])
    client = QdrantClient(url=settings.qdrant_url)
    client.recreate_collection(
        collection_name=settings.collection,
        vectors_config=models.VectorParams(size=actual_dimension, distance=models.Distance.COSINE),
    )
    points = [
        models.PointStruct(
            id=position,
            vector=vector,
            payload={"id": incident.id, "service": incident.service, "summary": incident.summary},
        )
        for position, (incident, vector) in enumerate(zip(incidents, vectors))
    ]
    client.upsert(collection_name=settings.collection, points=points)
    manifest = {
        "model": settings.ollama_model,
        "dimension": actual_dimension,
        "collection": settings.collection,
        "corpus_version": incidents[0].corpus_version,
        "corpus_sha256": corpus_sha256(settings.corpus_path),
        "records": len(incidents),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "threshold": None,
        "threshold_source": None,
    }
    settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    settings.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_manifest(settings: Settings) -> dict:
    if not settings.manifest_path.exists():
        raise RuntimeError("Índice não encontrado; execute build-index primeiro")
    return json.loads(settings.manifest_path.read_text(encoding="utf-8"))


def update_manifest(settings: Settings, **changes: object) -> dict:
    manifest = read_manifest(settings)
    manifest.update(changes)
    settings.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
