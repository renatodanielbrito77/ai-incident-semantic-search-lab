import json
from pathlib import Path

from .config import Settings
from .index import update_manifest
from .search import search


def load_evaluation(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(settings: Settings) -> dict:
    cases = load_evaluation(settings.evaluation_path)
    relevant = [case for case in cases if case["relevant_ids"]]
    no_match = [case for case in cases if not case["relevant_ids"]]
    hits = 0
    no_match_top_scores: list[float] = []
    details = []
    for case in cases:
        raw_results, _ = search(settings, case["query"], limit=3, apply_threshold=False)
        ids = [result.id for result in raw_results]
        if case["relevant_ids"]:
            hit = bool(set(ids) & set(case["relevant_ids"]))
            hits += hit
        elif raw_results:
            no_match_top_scores.append(raw_results[0].score)
        details.append({"query": case["query"], "expected": case["relevant_ids"], "returned": ids})
    if not no_match_top_scores:
        raise RuntimeError("A avaliação precisa de pelo menos uma consulta sem correspondência")
    threshold = max(no_match_top_scores) + settings.threshold_margin
    update_manifest(settings, threshold=round(threshold, 6), threshold_source="evaluation:no-match-top1+margin")
    return {
        "hit_at_3": hits / len(relevant) if relevant else 0.0,
        "relevant_queries": len(relevant),
        "no_match_queries": len(no_match),
        "threshold": round(threshold, 6),
        "details": details,
    }
