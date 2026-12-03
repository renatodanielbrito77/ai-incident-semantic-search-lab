from dataclasses import dataclass
from pathlib import Path
import os


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    corpus_path: Path = ROOT / "data" / "incidents.jsonl"
    evaluation_path: Path = ROOT / "data" / "evaluation.jsonl"
    manifest_path: Path = ROOT / "artifacts" / "index_manifest.json"
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "nomic-embed-text-v2-moe")
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection: str = os.getenv("QDRANT_COLLECTION", "incidents")
    default_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    threshold_margin: float = float(os.getenv("THRESHOLD_MARGIN", "0.02"))
