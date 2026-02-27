"""Tests for src/evaluator.py"""

import pytest
from src.evaluator import (
    reciprocal_rank,
    is_in_top_k,
    get_rank,
    AttributionEvaluator,
    EvaluationResult,
    save_results,
    load_results,
)


class TestReciprocalRank:
    def test_correct_at_rank_1(self):
        preds = [("alice", 0.9), ("bob", 0.5), ("carol", 0.3)]
        assert reciprocal_rank("alice", preds) == pytest.approx(1.0)

    def test_correct_at_rank_2(self):
        preds = [("bob", 0.9), ("alice", 0.5), ("carol", 0.3)]
        assert reciprocal_rank("alice", preds) == pytest.approx(0.5)

    def test_correct_at_rank_3(self):
        preds = [("bob", 0.9), ("carol", 0.5), ("alice", 0.3)]
        assert reciprocal_rank("alice", preds) == pytest.approx(1 / 3)

    def test_not_in_list(self):
        preds = [("bob", 0.9), ("carol", 0.5)]
        assert reciprocal_rank("alice", preds) == 0.0

    def test_empty_predictions(self):
        assert reciprocal_rank("alice", []) == 0.0


class TestIsInTopK:
    def test_in_top_1(self):
        preds = [("alice", 0.9), ("bob", 0.4)]
        assert is_in_top_k("alice", preds, k=1) is True

    def test_not_in_top_1(self):
        preds = [("bob", 0.9), ("alice", 0.4)]
        assert is_in_top_k("alice", preds, k=1) is False

    def test_in_top_5(self):
        preds = [
            ("bob", 0.9), ("carol", 0.8), ("dave", 0.7),
            ("eve", 0.6), ("alice", 0.5)
        ]
        assert is_in_top_k("alice", preds, k=5) is True
        assert is_in_top_k("alice", preds, k=4) is False

    def test_not_in_list(self):
        preds = [("bob", 0.9)]
        assert is_in_top_k("alice", preds, k=5) is False


class TestGetRank:
    def test_rank_1(self):
        preds = [("alice", 0.9), ("bob", 0.4)]
        assert get_rank("alice", preds) == 1

    def test_rank_3(self):
        preds = [("bob", 0.9), ("carol", 0.6), ("alice", 0.3)]
        assert get_rank("alice", preds) == 3

    def test_not_found(self):
        preds = [("bob", 0.9), ("carol", 0.6)]
        assert get_rank("alice", preds) == 3  # len + 1 = 3


class TestAttributionEvaluator:
    def setup_method(self):
        self.evaluator = AttributionEvaluator()

    def test_perfect_predictions(self):
        true_labels = ["alice", "bob", "carol"]
        preds = [
            [("alice", 0.9), ("bob", 0.4)],
            [("bob", 0.9), ("alice", 0.3)],
            [("carol", 0.9), ("alice", 0.2)],
        ]
        result = self.evaluator.evaluate(true_labels, preds)
        assert result.top_1_accuracy == pytest.approx(1.0)
        assert result.mrr == pytest.approx(1.0)
        assert result.avg_rank == pytest.approx(1.0)

    def test_worst_predictions(self):
        true_labels = ["alice", "bob"]
        preds = [
            [("bob", 0.9), ("alice", 0.1)],  # alice at rank 2
            [("alice", 0.9), ("bob", 0.1)],  # bob at rank 2
        ]
        result = self.evaluator.evaluate(true_labels, preds)
        assert result.top_1_accuracy == pytest.approx(0.0)
        assert result.top_5_accuracy == pytest.approx(1.0)
        assert result.mrr == pytest.approx(0.5)

    def test_empty_inputs(self):
        result = self.evaluator.evaluate([], [])
        assert result.num_queries == 0
        assert result.top_1_accuracy == 0.0
        assert result.mrr == 0.0

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            self.evaluator.evaluate(["alice"], [])

    def test_num_queries_correct(self):
        true_labels = ["alice", "bob", "carol"]
        preds = [
            [("alice", 0.9)],
            [("bob", 0.9)],
            [("carol", 0.9)],
        ]
        result = self.evaluator.evaluate(true_labels, preds)
        assert result.num_queries == 3

    def test_partial_correct(self):
        true_labels = ["alice", "bob", "carol"]
        preds = [
            [("alice", 0.9), ("bob", 0.5)],   # correct
            [("alice", 0.9), ("bob", 0.5)],   # wrong (bob at rank 2)
            [("carol", 0.9), ("bob", 0.5)],   # correct
        ]
        result = self.evaluator.evaluate(true_labels, preds)
        assert result.top_1_accuracy == pytest.approx(2 / 3)
        assert result.mrr == pytest.approx((1.0 + 0.5 + 1.0) / 3)

    def test_top_5_accuracy(self):
        true_labels = ["alice"]
        preds = [[
            ("b", 0.9), ("c", 0.8), ("d", 0.7), ("e", 0.6), ("alice", 0.5)
        ]]
        result = self.evaluator.evaluate(true_labels, preds)
        assert result.top_1_accuracy == pytest.approx(0.0)
        assert result.top_5_accuracy == pytest.approx(1.0)

    def test_evaluate_per_query(self):
        true_labels = ["alice", "bob"]
        preds = [
            [("alice", 0.9), ("bob", 0.4)],
            [("alice", 0.9), ("bob", 0.4)],
        ]
        per_query = self.evaluator.evaluate_per_query(true_labels, preds)
        assert len(per_query) == 2
        assert per_query[0]["true_label"] == "alice"
        assert per_query[0]["correct_top1"] is True
        assert per_query[1]["true_label"] == "bob"
        assert per_query[1]["correct_top1"] is False
        assert per_query[1]["correct_top5"] is True


class TestEvaluationResult:
    def test_to_dict(self):
        result = EvaluationResult(
            num_queries=10,
            top_1_accuracy=0.7,
            top_5_accuracy=0.9,
            top_10_accuracy=0.95,
            mrr=0.8,
            avg_rank=1.5,
        )
        d = result.to_dict()
        assert d["num_queries"] == 10
        assert d["top_1_accuracy"] == pytest.approx(0.7)
        assert d["mrr"] == pytest.approx(0.8)

    def test_str_representation(self):
        result = EvaluationResult(
            num_queries=5,
            top_1_accuracy=0.6,
            top_5_accuracy=0.8,
            top_10_accuracy=0.9,
            mrr=0.7,
            avg_rank=2.1,
        )
        s = str(result)
        assert "0.600" in s
        assert "0.700" in s


class TestSaveLoadResults:
    def test_save_and_load(self, tmp_path):
        data = {"metrics": {"top_1_accuracy": 0.75}, "num_samples": 100}
        output_path = str(tmp_path / "results.json")
        save_results(data, output_path)
        loaded = load_results(output_path)
        assert loaded["metrics"]["top_1_accuracy"] == pytest.approx(0.75)
        assert loaded["num_samples"] == 100
