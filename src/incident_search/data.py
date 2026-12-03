import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Incident:
    id: str
    service: str
    summary: str
    details: str
    corpus_version: str

    @property
    def document(self) -> str:
        return f"{self.summary}. {self.details}"


def load_incidents(path: Path) -> list[Incident]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            records.append(Incident(**record))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Registro inválido em {path}:{line_number}") from exc
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("O corpus contém IDs duplicados")
    if not records:
        raise ValueError("O corpus está vazio")
    return records


def corpus_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
