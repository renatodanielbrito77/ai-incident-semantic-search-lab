import argparse
import json

from .config import Settings
from .data import load_incidents
from .evaluate import evaluate
from .index import build_index
from .search import search


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description="Busca semântica local de incidentes fictícios")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build-index", help="recria o índice no Qdrant")
    build.add_argument("--dimension", type=int, default=settings.default_dimension)
    query = subparsers.add_parser("search", help="busca os três incidentes mais próximos")
    query.add_argument("query")
    query.add_argument("--limit", type=int, default=3)
    eval_parser = subparsers.add_parser("evaluate", help="calibra o limiar e calcula Hit@3")
    eval_parser.add_argument("--json", action="store_true", dest="as_json")
    subparsers.add_parser("validate-corpus", help="valida quantidade e esquema do corpus")
    args = parser.parse_args()

    if args.command == "build-index":
        print(json.dumps(build_index(settings, args.dimension), ensure_ascii=False, indent=2))
    elif args.command == "search":
        results, threshold = search(settings, args.query, args.limit)
        print(f"Busca: {args.query}")
        if threshold is not None:
            print(f"Limiar aplicado: {threshold:.3f}")
        if not results:
            print("Nenhuma correspondência acima do limiar.")
        for position, result in enumerate(results, 1):
            print(f"{position}. {result.id} | {result.service} | {result.summary} | score={result.score:.4f}")
    elif args.command == "evaluate":
        report = evaluate(settings)
        print(json.dumps(report, ensure_ascii=False, indent=2) if args.as_json else f"Hit@3: {report['hit_at_3']:.1%}\nLimiar calibrado: {report['threshold']:.4f}")
    else:
        incidents = load_incidents(settings.corpus_path)
        if len(incidents) != 30:
            raise SystemExit(f"Corpus esperado: 30 registros; encontrado: {len(incidents)}")
        print(f"Corpus válido: {len(incidents)} incidentes fictícios")


if __name__ == "__main__":
    main()
