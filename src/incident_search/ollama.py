from collections.abc import Sequence
import httpx


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, dimension: int | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        payload: dict[str, object] = {"model": self.model, "input": list(texts)}
        if self.dimension is not None:
            payload["dimensions"] = self.dimension
        try:
            response = httpx.post(f"{self.base_url}/api/embed", json=payload, timeout=180)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Não foi possível gerar embeddings em {self.base_url}. "
                "Verifique se o Ollama está em execução e se o modelo foi baixado."
            ) from exc
        data = response.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError("Resposta do Ollama não contém embeddings na quantidade esperada")
        vectors = [[float(value) for value in vector] for vector in embeddings]
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise RuntimeError("O Ollama retornou vetores com dimensões diferentes")
        if self.dimension is not None and dimensions != {self.dimension}:
            raise RuntimeError(f"Dimensão retornada {dimensions} diferente de {self.dimension}")
        return vectors
