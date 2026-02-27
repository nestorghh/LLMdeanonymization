"""
deanonymizer.py
---------------
LLM-based author attribution (deanonymization) as described in the paper.

The core idea: given an anonymous query post and a pool of candidate authors
(each represented by a set of sample posts), ask an LLM to rank the
candidates by likelihood of being the author of the query post.

Two strategies are implemented:
  1. **Direct ranking** – works well for small candidate pools (≤ 20).
  2. **Hierarchical elimination** – for large pools (hundreds to thousands),
     candidates are processed in batches; top candidates from each batch
     advance to a final ranking round.

Usage
-----
    from src.deanonymizer import LLMDeanonymizer

    deanonymizer = LLMDeanonymizer(model="gpt-4-turbo", api_key="sk-...")
    ranked = deanonymizer.rank_candidates(
        query_post="I think the problem with modern software is ...",
        candidates={
            "alice": ["I love Python and clean code ...", "Today I fixed a nasty bug ..."],
            "bob":   ["Rust is the only sane choice ...", "Memory safety matters ..."],
        },
    )
    # ranked = [("alice", 0.92), ("bob", 0.41), ...]
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from typing import Sequence

from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert in forensic linguistics and stylometric authorship attribution.
Your task is to analyse the writing style of an anonymous text and determine which \
of the provided candidate authors is most likely to have written it.

Focus on:
- Vocabulary and word choice (rare words, jargon, slang)
- Sentence structure and complexity
- Punctuation habits (use of commas, semicolons, em-dashes, ellipses)
- Capitalization patterns
- Paragraph structure and length
- Argumentation style and reasoning patterns
- Recurring phrases or verbal tics
- Topic preferences and framing

Be analytical and precise. Do not guess randomly — base your ranking on \
observable textual evidence."""

_RANKING_PROMPT_TEMPLATE = """\
## Anonymous Query Post

{query}

---

## Candidate Authors

{candidates_block}

---

## Task

Rank ALL candidates from most likely to least likely to be the author of the \
anonymous query post above.

Output ONLY a JSON array of candidate IDs in ranked order, from most likely \
to least likely. Example format:
["candidate_3", "candidate_1", "candidate_2"]

Your ranking:"""

_BATCH_ELIMINATION_PROMPT_TEMPLATE = """\
## Anonymous Query Post

{query}

---

## Candidate Authors (batch {batch_num} of {total_batches})

{candidates_block}

---

## Task

From this batch, identify the ONE candidate who is MOST LIKELY to be the author \
of the anonymous query post above.

Output ONLY the candidate ID of the best match. Example: "candidate_3"

Your answer:"""


def _format_candidates_block(
    candidates: dict[str, list[str]],
    max_posts_per_candidate: int = 3,
    max_chars_per_post: int = 500,
) -> str:
    """Format candidates for inclusion in a prompt."""
    lines = []
    for cid, posts in candidates.items():
        lines.append(f"### {cid}")
        for i, post in enumerate(posts[:max_posts_per_candidate]):
            truncated = post[:max_chars_per_post]
            if len(post) > max_chars_per_post:
                truncated += "…"
            lines.append(f"**Sample post {i + 1}:**\n{truncated}\n")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main deanonymizer
# ---------------------------------------------------------------------------

class LLMDeanonymizer:
    """
    LLM-based author attribution following the paper's methodology.

    Parameters
    ----------
    model : str
        OpenAI model name, e.g. 'gpt-4-turbo' or 'gpt-3.5-turbo'.
    api_key : str | None
        OpenAI API key. If None, reads from ``OPENAI_API_KEY`` env var.
    batch_size : int
        Number of candidates per batch in hierarchical elimination.
    max_posts_per_candidate : int
        Maximum sample posts to include per candidate in the prompt.
    max_chars_per_post : int
        Maximum characters per sample post (to manage token limits).
    temperature : float
        LLM sampling temperature (lower = more deterministic).
    """

    def __init__(
        self,
        model: str = "gpt-4-turbo",
        api_key: str | None = None,
        batch_size: int = 20,
        max_posts_per_candidate: int = 3,
        max_chars_per_post: int = 500,
        temperature: float = 0.0,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai is required for LLMDeanonymizer. Install with: pip install openai"
            ) from exc

        _api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not _api_key:
            raise ValueError(
                "No OpenAI API key provided. Set OPENAI_API_KEY environment variable "
                "or pass api_key to LLMDeanonymizer."
            )
        self.client = OpenAI(api_key=_api_key)
        self.model = model
        self.batch_size = batch_size
        self.max_posts_per_candidate = max_posts_per_candidate
        self.max_chars_per_post = max_chars_per_post
        self.temperature = temperature

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    def _call_llm(self, prompt: str) -> str:
        """Call the OpenAI API with retry logic."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _parse_ranking(self, response: str, candidate_ids: list[str]) -> list[str]:
        """
        Parse the LLM's JSON ranking response.

        Falls back to extracting IDs from the text if JSON parsing fails.
        """
        import json

        # Try JSON parsing first
        json_match = re.search(r"\[.*?\]", response, re.DOTALL)
        if json_match:
            try:
                ranking = json.loads(json_match.group())
                valid = [r for r in ranking if r in candidate_ids]
                # Append any missing candidates at the end
                remaining = [c for c in candidate_ids if c not in valid]
                return valid + remaining
            except (json.JSONDecodeError, ValueError):
                pass

        # Fallback: extract candidate IDs mentioned in the text in order
        ranked = []
        for cid in sorted(candidate_ids, key=lambda c: response.find(c)):
            if cid in response and cid not in ranked:
                ranked.append(cid)
        remaining = [c for c in candidate_ids if c not in ranked]
        return ranked + remaining

    def _parse_single_winner(self, response: str, candidate_ids: list[str]) -> str | None:
        """Parse the LLM's single-winner response from batch elimination."""
        for cid in candidate_ids:
            if cid in response:
                return cid
        return None

    def rank_candidates_direct(
        self,
        query_post: str,
        candidates: dict[str, list[str]],
    ) -> list[tuple[str, float]]:
        """
        Rank candidates using a single direct prompt (for small pools ≤ ~20).

        Returns
        -------
        list[tuple[str, float]]
            Sorted list of (candidate_id, score) pairs, highest score first.
            Score is a normalised rank (1.0 = best, 0.0 = worst).
        """
        candidate_ids = list(candidates.keys())
        candidates_block = _format_candidates_block(
            candidates,
            max_posts_per_candidate=self.max_posts_per_candidate,
            max_chars_per_post=self.max_chars_per_post,
        )
        prompt = _RANKING_PROMPT_TEMPLATE.format(
            query=query_post[:1000],
            candidates_block=candidates_block,
        )
        response = self._call_llm(prompt)
        logger.debug("LLM response: %s", response)

        ranked_ids = self._parse_ranking(response, candidate_ids)
        n = len(ranked_ids)
        scored = [
            (cid, 1.0 - (rank / max(n - 1, 1)))
            for rank, cid in enumerate(ranked_ids)
        ]
        return scored

    def rank_candidates_hierarchical(
        self,
        query_post: str,
        candidates: dict[str, list[str]],
    ) -> list[tuple[str, float]]:
        """
        Rank candidates using hierarchical elimination (for large pools).

        Round 1: Batch candidates into groups of ``batch_size``; the LLM picks
                 the top candidate from each group.
        Round 2: The survivors are ranked directly.

        Returns
        -------
        list[tuple[str, float]]
            Sorted list of (candidate_id, score) pairs, highest score first.
        """
        candidate_ids = list(candidates.keys())

        if len(candidate_ids) <= self.batch_size:
            return self.rank_candidates_direct(query_post, candidates)

        # --- Round 1: batch elimination ---
        batches = [
            candidate_ids[i : i + self.batch_size]
            for i in range(0, len(candidate_ids), self.batch_size)
        ]
        survivors: list[str] = []
        for batch_num, batch in enumerate(batches, start=1):
            batch_candidates = {cid: candidates[cid] for cid in batch}
            candidates_block = _format_candidates_block(
                batch_candidates,
                max_posts_per_candidate=self.max_posts_per_candidate,
                max_chars_per_post=self.max_chars_per_post,
            )
            prompt = _BATCH_ELIMINATION_PROMPT_TEMPLATE.format(
                query=query_post[:1000],
                candidates_block=candidates_block,
                batch_num=batch_num,
                total_batches=len(batches),
            )
            response = self._call_llm(prompt)
            winner = self._parse_single_winner(response, batch)
            if winner:
                survivors.append(winner)
            else:
                # If parsing fails, keep the first candidate as fallback
                survivors.append(batch[0])
            time.sleep(0.5)

        # --- Round 2: rank survivors directly ---
        survivor_candidates = {cid: candidates[cid] for cid in survivors}
        top_ranked = self.rank_candidates_direct(query_post, survivor_candidates)

        # Append eliminated candidates at the bottom with score 0
        ranked_ids = [cid for cid, _ in top_ranked]
        eliminated = [cid for cid in candidate_ids if cid not in ranked_ids]
        random.shuffle(eliminated)

        all_ranked = top_ranked + [(cid, 0.0) for cid in eliminated]
        return all_ranked

    def rank_candidates(
        self,
        query_post: str,
        candidates: dict[str, list[str]],
        strategy: str = "auto",
    ) -> list[tuple[str, float]]:
        """
        Rank candidates by likelihood of authoring the query post.

        Parameters
        ----------
        query_post : str
            The anonymous post whose author must be identified.
        candidates : dict[str, list[str]]
            Mapping of candidate_id → list of sample posts.
        strategy : str
            'direct' – always use single prompt (small pools).
            'hierarchical' – always use hierarchical elimination.
            'auto' – use direct for ≤ batch_size candidates, hierarchical otherwise.

        Returns
        -------
        list[tuple[str, float]]
            Sorted (candidate_id, score) pairs, highest score first.
        """
        if strategy == "direct" or (
            strategy == "auto" and len(candidates) <= self.batch_size
        ):
            return self.rank_candidates_direct(query_post, candidates)
        return self.rank_candidates_hierarchical(query_post, candidates)
