"""Tests for src/deanonymizer.py (mocked LLM calls)"""

from unittest.mock import MagicMock, patch
import pytest

from src.deanonymizer import (
    LLMDeanonymizer,
    _format_candidates_block,
    _SYSTEM_PROMPT,
)


class TestFormatCandidatesBlock:
    def test_contains_candidate_ids(self):
        candidates = {
            "alice": ["I love Python.", "Deep learning is fascinating."],
            "bob": ["The market is volatile.", "Economy is uncertain."],
        }
        block = _format_candidates_block(candidates, max_posts_per_candidate=2)
        assert "alice" in block
        assert "bob" in block

    def test_truncates_long_posts(self):
        long_text = "x" * 1000
        candidates = {"alice": [long_text]}
        block = _format_candidates_block(
            candidates, max_posts_per_candidate=1, max_chars_per_post=100
        )
        assert "…" in block
        assert len([line for line in block.split("\n") if "x" in line]) > 0

    def test_limits_posts_per_candidate(self):
        candidates = {"alice": ["Post 1.", "Post 2.", "Post 3.", "Post 4."]}
        block = _format_candidates_block(
            candidates, max_posts_per_candidate=2, max_chars_per_post=500
        )
        # Only "Sample post 1" and "Sample post 2" should appear, not 3 or 4
        assert "Sample post 1" in block
        assert "Sample post 2" in block
        assert "Sample post 3" not in block

    def test_empty_candidates(self):
        block = _format_candidates_block({})
        assert block.strip() == ""


class TestLLMDeanonymizer:
    def _make_deanonymizer(self):
        """Create a LLMDeanonymizer with a mocked OpenAI client."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            deanonymizer = LLMDeanonymizer(model="gpt-4-turbo")
        # Replace the real client with a mock
        mock_client = MagicMock()
        deanonymizer.client = mock_client
        return deanonymizer, mock_client

    def _setup_mock_response(self, mock_client, content: str):
        """Set up mock_client to return content from chat.completions.create."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = content
        mock_client.chat.completions.create.return_value = mock_response

    def test_no_api_key_raises(self):
        with patch.dict("os.environ", {}, clear=True):
            import os
            os.environ.pop("OPENAI_API_KEY", None)
            with pytest.raises((ValueError, Exception)):
                LLMDeanonymizer(model="gpt-4-turbo")

    def test_rank_candidates_direct_correct_winner(self):
        deanonymizer, mock_client = self._make_deanonymizer()
        self._setup_mock_response(mock_client, '["alice", "bob", "carol"]')

        candidates = {
            "alice": ["I love Python and open source."],
            "bob": ["Finance is my passion."],
            "carol": ["I cook Italian food."],
        }
        result = deanonymizer.rank_candidates_direct(
            query_post="Open source software is the future.",
            candidates=candidates,
        )
        assert result[0][0] == "alice"
        assert result[0][1] == pytest.approx(1.0)

    def test_rank_candidates_direct_all_candidates_returned(self):
        deanonymizer, mock_client = self._make_deanonymizer()
        self._setup_mock_response(mock_client, '["alice", "bob"]')

        candidates = {"alice": ["Post 1"], "bob": ["Post 2"]}
        result = deanonymizer.rank_candidates_direct(
            query_post="A test query.",
            candidates=candidates,
        )
        assert len(result) == 2
        assert set(cid for cid, _ in result) == {"alice", "bob"}

    def test_parse_ranking_json_format(self):
        deanonymizer, _ = self._make_deanonymizer()
        candidate_ids = ["c1", "c2", "c3"]
        response = '["c2", "c3", "c1"]'
        ranked = deanonymizer._parse_ranking(response, candidate_ids)
        assert ranked == ["c2", "c3", "c1"]

    def test_parse_ranking_malformed_json_fallback(self):
        deanonymizer, _ = self._make_deanonymizer()
        candidate_ids = ["c1", "c2"]
        # Malformed JSON but contains IDs
        response = "I think c1 is the most likely, then c2."
        ranked = deanonymizer._parse_ranking(response, candidate_ids)
        # Should return both, with c1 first
        assert "c1" in ranked
        assert "c2" in ranked

    def test_parse_ranking_missing_candidates_appended(self):
        deanonymizer, _ = self._make_deanonymizer()
        candidate_ids = ["c1", "c2", "c3"]
        # Response only mentions c1 and c3
        response = '["c1", "c3"]'
        ranked = deanonymizer._parse_ranking(response, candidate_ids)
        assert ranked[0] == "c1"
        assert ranked[1] == "c3"
        assert "c2" in ranked  # appended at end
        assert len(ranked) == 3

    def test_parse_single_winner(self):
        deanonymizer, _ = self._make_deanonymizer()
        candidate_ids = ["c1", "c2", "c3"]
        assert deanonymizer._parse_single_winner("c2", candidate_ids) == "c2"
        assert deanonymizer._parse_single_winner("xyz", candidate_ids) is None

    def test_rank_candidates_auto_direct_small(self):
        """Auto strategy should use direct for <= batch_size candidates."""
        deanonymizer, mock_client = self._make_deanonymizer()
        deanonymizer.batch_size = 20
        self._setup_mock_response(mock_client, '["alice", "bob"]')

        candidates = {"alice": ["Post 1"], "bob": ["Post 2"]}
        result = deanonymizer.rank_candidates(
            "Test query", candidates, strategy="auto"
        )
        assert len(result) == 2

    def test_rank_candidates_hierarchical_large_pool(self):
        """Hierarchical strategy calls the LLM multiple times for large pools."""
        deanonymizer, mock_client = self._make_deanonymizer()
        deanonymizer.batch_size = 2  # Force batching

        def mock_completion(**kwargs):
            messages = kwargs.get("messages", [])
            user_msg = messages[-1]["content"] if messages else ""
            mock_resp = MagicMock()
            # For batch elimination, return a single candidate ID
            # For final ranking, return a JSON array
            if "batch" in user_msg.lower() or "ONE candidate" in user_msg:
                mock_resp.choices[0].message.content = "c1"
            else:
                mock_resp.choices[0].message.content = '["c1", "c2"]'
            return mock_resp

        mock_client.chat.completions.create.side_effect = mock_completion

        candidates = {
            "c1": ["I write about Python."],
            "c2": ["I write about finance."],
            "c3": ["I write about cooking."],
            "c4": ["I write about sports."],
        }
        result = deanonymizer.rank_candidates_hierarchical(
            query_post="Python programming tips.",
            candidates=candidates,
        )
        assert len(result) == len(candidates)
        # All candidates should be present
        assert set(cid for cid, _ in result) == set(candidates.keys())
