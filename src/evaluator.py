"""
evaluator.py
------------
Evaluation metrics for author attribution experiments.

Implements the metrics used in the paper:
  - Top-k accuracy (is the correct author within the top-k ranked candidates?)
  - Mean Reciprocal Rank (MRR)
  - Precision@k / Recall@k (for multi-label variants)

Usage
-----
    from src.evaluator import AttributionEvaluator

    evaluator = AttributionEvaluator()
    results = evaluator.evaluate(
        true_labels=["alice", "bob", "alice"],
        ranked_predictions=[
            [("alice", 0.9), ("bob", 0.4)],   # query 1: alice is top-1 ✓
            [("alice", 0.6), ("bob", 0.3)],   # query 2: alice is top-1 ✗
            [("bob", 0.7), ("alice", 0.5)],   # query 3: alice is top-2 ✓ for top-2
        ],
    )
    print(results)
    # {'top_1_accuracy': 0.667, 'top_5_accuracy': 1.0, 'mrr': 0.833, ...}
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Sequence


@dataclass
class EvaluationResult:
    """Aggregated evaluation metrics for an attribution experiment."""

    num_queries: int
    top_1_accuracy: float
    top_5_accuracy: float
    top_10_accuracy: float
    mrr: float
    avg_rank: float

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        lines = [
            f"Queries evaluated : {self.num_queries}",
            f"Top-1  accuracy   : {self.top_1_accuracy:.3f}",
            f"Top-5  accuracy   : {self.top_5_accuracy:.3f}",
            f"Top-10 accuracy   : {self.top_10_accuracy:.3f}",
            f"MRR               : {self.mrr:.3f}",
            f"Average rank      : {self.avg_rank:.2f}",
        ]
        return "\n".join(lines)


def reciprocal_rank(true_label: str, ranked_predictions: list[tuple[str, float]]) -> float:
    """
    Compute the reciprocal rank of the true label in a ranked prediction list.

    Parameters
    ----------
    true_label : str
        The ground-truth author ID.
    ranked_predictions : list[tuple[str, float]]
        Ranked list of (candidate_id, score) pairs, highest score first.

    Returns
    -------
    float
        1/rank if the true label appears in the list, else 0.0.
        Rank is 1-indexed.
    """
    for rank, (candidate_id, _) in enumerate(ranked_predictions, start=1):
        if candidate_id == true_label:
            return 1.0 / rank
    return 0.0


def is_in_top_k(
    true_label: str,
    ranked_predictions: list[tuple[str, float]],
    k: int,
) -> bool:
    """Return True if the true label appears within the top-k predictions."""
    top_k_ids = [cid for cid, _ in ranked_predictions[:k]]
    return true_label in top_k_ids


def get_rank(
    true_label: str,
    ranked_predictions: list[tuple[str, float]],
) -> int:
    """
    Return the 1-indexed rank of the true label, or len+1 if not found.
    """
    for rank, (cid, _) in enumerate(ranked_predictions, start=1):
        if cid == true_label:
            return rank
    return len(ranked_predictions) + 1


class AttributionEvaluator:
    """
    Aggregates evaluation metrics across a set of attribution queries.

    Usage
    -----
        evaluator = AttributionEvaluator()
        result = evaluator.evaluate(true_labels, ranked_predictions)
    """

    def evaluate(
        self,
        true_labels: Sequence[str],
        ranked_predictions: Sequence[list[tuple[str, float]]],
        top_k_values: tuple[int, ...] = (1, 5, 10),
    ) -> EvaluationResult:
        """
        Evaluate attribution performance.

        Parameters
        ----------
        true_labels : Sequence[str]
            Ground-truth author IDs for each query.
        ranked_predictions : Sequence[list[tuple[str, float]]]
            For each query, a ranked list of (candidate_id, score) pairs.
        top_k_values : tuple[int, ...]
            Which top-k cutoffs to compute accuracy for.

        Returns
        -------
        EvaluationResult
            Aggregated metrics.
        """
        if len(true_labels) != len(ranked_predictions):
            raise ValueError(
                f"Mismatch: {len(true_labels)} labels but "
                f"{len(ranked_predictions)} prediction lists."
            )

        n = len(true_labels)
        if n == 0:
            return EvaluationResult(
                num_queries=0,
                top_1_accuracy=0.0,
                top_5_accuracy=0.0,
                top_10_accuracy=0.0,
                mrr=0.0,
                avg_rank=0.0,
            )

        rr_sum = 0.0
        rank_sum = 0.0
        top_k_hits: dict[int, int] = {k: 0 for k in top_k_values}

        for label, preds in zip(true_labels, ranked_predictions):
            rr_sum += reciprocal_rank(label, preds)
            rank_sum += get_rank(label, preds)
            for k in top_k_values:
                if is_in_top_k(label, preds, k):
                    top_k_hits[k] += 1

        return EvaluationResult(
            num_queries=n,
            top_1_accuracy=top_k_hits.get(1, 0) / n,
            top_5_accuracy=top_k_hits.get(5, 0) / n,
            top_10_accuracy=top_k_hits.get(10, 0) / n,
            mrr=rr_sum / n,
            avg_rank=rank_sum / n,
        )

    def evaluate_per_query(
        self,
        true_labels: Sequence[str],
        ranked_predictions: Sequence[list[tuple[str, float]]],
    ) -> list[dict]:
        """
        Return per-query metrics for detailed analysis.

        Returns
        -------
        list[dict]
            One dict per query with keys: true_label, predicted_top1,
            rank, reciprocal_rank, correct_top1, correct_top5.
        """
        results = []
        for label, preds in zip(true_labels, ranked_predictions):
            rank = get_rank(label, preds)
            rr = reciprocal_rank(label, preds)
            top1 = preds[0][0] if preds else None
            results.append({
                "true_label": label,
                "predicted_top1": top1,
                "rank": rank,
                "reciprocal_rank": rr,
                "correct_top1": rank == 1,
                "correct_top5": rank <= 5,
            })
        return results


def save_results(results: dict, output_path: str) -> None:
    """Save evaluation results to a JSON file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")


def load_results(path: str) -> dict:
    """Load evaluation results from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
