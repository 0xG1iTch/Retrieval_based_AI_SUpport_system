"""
Evaluation framework for the RAG system.

Usage:
    Add ground truth labels to data/eval_set.json in format:
    [{"query": "...", "expected_response_key": "..."}]

    Then run: python -m src.eval
"""

import json
from src.retrieval import search


def evaluate(eval_path: str, response_texts: list[str], response_embeddings: list[list[float]]) -> dict:
    """
    Evaluate the retrieval system against a labeled eval set.

    Args:
        eval_path: Path to JSON file with ground truth labels
        response_texts: List of response strings
        response_embeddings: Precomputed embeddings for responses

    Returns:
        metrics dict with accuracy, avg confidence, and failure cases
    """
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    correct = 0
    failures = []
    confidences = []

    for item in eval_set:
        query = item["query"]
        expected = item["expected_response"]

        best_response, confidence = search(query, response_texts, response_embeddings)
        confidences.append(confidence)

        if best_response.strip().lower() == expected.strip().lower():
            correct += 1
        else:
            failures.append({
                "query": query,
                "expected": expected,
                "got": best_response,
                "confidence": confidence,
            })

    total = len(eval_set)
    accuracy = correct / total if total > 0 else 0

    metrics = {
        "total": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "avg_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0,
        "failures": failures,
    }

    print(f"\nEval Results:")
    print(f"  Accuracy:        {accuracy:.1%} ({correct}/{total})")
    print(f"  Avg Confidence:  {metrics['avg_confidence']:.1%}")
    print(f"  Failures:        {len(failures)}")

    return metrics
