"""
data_collector.py
-----------------
Reddit data collection for the LLM deanonymization experiments.

The strategy mirrors the paper's approach:
  1. Identify "anchor users" – Reddit accounts that have explicitly linked
     their pseudonymous username to a real identity (e.g. academics on
     r/MachineLearning, authors on r/IAmA).
  2. For each anchor user, collect both their regular pseudonymous posts and
     the posts in which they revealed their identity.
  3. Save to a JSONL file where each line represents one user with their
     posts and metadata.

Usage
-----
  python src/data_collector.py \\
      --output data/reddit_dataset.jsonl \\
      --num_users 100 \\
      --posts_per_user 50

Environment variables (see .env.example)
-----------------------------------------
  REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Generator

import praw
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Subreddits where users commonly reveal their real identity.
# These serve as anchor points to link pseudonymous accounts to real people.
# ---------------------------------------------------------------------------
IDENTITY_SUBREDDITS: list[str] = [
    "IAmA",          # "I Am A [profession/person], Ask Me Anything"
    "science",       # Scientists often post with institutional credentials
    "MachineLearning",
    "AskAcademia",
    "academia",
    "GradSchool",
    "medicine",
    "law",
    "personalfinance",
    "programming",
]

# Keyword patterns that suggest a user is identifying themselves
IDENTITY_KEYWORDS: list[str] = [
    "my name is",
    "i am a",
    "i'm a",
    "i work at",
    "i'm the author",
    "i wrote",
    "proof:",
    "verification:",
    "ama",
]


@dataclass
class RedditPost:
    """A single Reddit post (submission or comment)."""

    post_id: str
    subreddit: str
    title: str | None          # Only for submissions
    body: str
    score: int
    created_utc: float
    permalink: str
    is_identity_post: bool = False


@dataclass
class AnchorUser:
    """A Reddit user whose pseudonymous account can be linked to a real identity."""

    username: str
    identity_posts: list[RedditPost] = field(default_factory=list)
    pseudonymous_posts: list[RedditPost] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "username": self.username,
            "identity_posts": [asdict(p) for p in self.identity_posts],
            "pseudonymous_posts": [asdict(p) for p in self.pseudonymous_posts],
        }


class RedditCollector:
    """
    Collects Reddit data for the deanonymization benchmark.

    Parameters
    ----------
    client_id : str
        Reddit API client ID.
    client_secret : str
        Reddit API client secret.
    user_agent : str
        Reddit API user-agent string.
    posts_per_user : int
        Maximum number of pseudonymous posts to collect per user.
    min_post_length : int
        Minimum character length for a post to be included.
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        user_agent: str,
        posts_per_user: int = 50,
        min_post_length: int = 100,
    ) -> None:
        self.reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        self.posts_per_user = posts_per_user
        self.min_post_length = min_post_length

    def _is_identity_post(self, text: str) -> bool:
        """Return True if the post text contains identity-revealing keywords."""
        text_lower = text.lower()
        return any(kw in text_lower for kw in IDENTITY_KEYWORDS)

    def _get_post_body(self, item: praw.models.Submission | praw.models.Comment) -> str:
        """Extract text body from a submission or comment."""
        if isinstance(item, praw.models.Submission):
            return (item.selftext or "").strip()
        return (item.body or "").strip()

    def _post_from_item(
        self,
        item: praw.models.Submission | praw.models.Comment,
        is_identity: bool = False,
    ) -> RedditPost | None:
        """Convert a PRAW item to a RedditPost; return None if too short."""
        body = self._get_post_body(item)
        if len(body) < self.min_post_length:
            return None
        title = getattr(item, "title", None)
        return RedditPost(
            post_id=item.id,
            subreddit=str(item.subreddit),
            title=title,
            body=body,
            score=item.score,
            created_utc=item.created_utc,
            permalink=item.permalink,
            is_identity_post=is_identity,
        )

    def find_anchor_users(self, limit: int = 200) -> Generator[str, None, None]:
        """
        Search identity subreddits for users who self-identify.

        Yields Reddit usernames that appear to be anchor users.
        """
        seen: set[str] = set()
        for subreddit_name in IDENTITY_SUBREDDITS:
            logger.info("Scanning r/%s for anchor users …", subreddit_name)
            try:
                subreddit = self.reddit.subreddit(subreddit_name)
                for post in subreddit.search("IAmA OR proof OR verification", limit=limit):
                    if post.author is None or post.author.name in seen:
                        continue
                    body = self._get_post_body(post)
                    if self._is_identity_post(f"{post.title or ''} {body}"):
                        seen.add(post.author.name)
                        yield post.author.name
                time.sleep(0.5)  # Respect Reddit API rate limits
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning("Error scanning r/%s: %s", subreddit_name, exc)

    def collect_user(self, username: str) -> AnchorUser | None:
        """
        Collect posts for a single anchor user.

        Returns an AnchorUser with identity_posts and pseudonymous_posts,
        or None if the user does not meet quality criteria.
        """
        user = AnchorUser(username=username)
        try:
            redditor = self.reddit.redditor(username)
            all_comments = list(redditor.comments.new(limit=self.posts_per_user * 3))
            all_submissions = list(redditor.submissions.new(limit=self.posts_per_user))
            all_items = all_submissions + all_comments

            for item in all_items:
                body = self._get_post_body(item)
                is_identity = self._is_identity_post(body)
                post = self._post_from_item(item, is_identity=is_identity)
                if post is None:
                    continue
                if is_identity:
                    user.identity_posts.append(post)
                else:
                    user.pseudonymous_posts.append(post)

                if len(user.pseudonymous_posts) >= self.posts_per_user:
                    break

            if not user.identity_posts or len(user.pseudonymous_posts) < 5:
                return None
            return user
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Error collecting user %s: %s", username, exc)
            return None

    def collect_dataset(
        self,
        output_path: str,
        num_users: int = 100,
    ) -> None:
        """
        Collect a full dataset and write it to a JSONL file.

        Parameters
        ----------
        output_path : str
            Path to the output JSONL file.
        num_users : int
            Target number of anchor users to collect.
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        collected = 0
        with open(output_path, "w", encoding="utf-8") as out_file:
            for username in tqdm(
                self.find_anchor_users(limit=num_users * 5),
                desc="Collecting users",
                unit="user",
            ):
                if collected >= num_users:
                    break
                user = self.collect_user(username)
                if user is None:
                    continue
                out_file.write(json.dumps(user.to_dict()) + "\n")
                out_file.flush()
                collected += 1
                logger.info(
                    "Collected user %s (%d/%d): %d identity posts, %d pseudonymous posts",
                    username,
                    collected,
                    num_users,
                    len(user.identity_posts),
                    len(user.pseudonymous_posts),
                )
                time.sleep(1.0)  # Respect Reddit API rate limits

        logger.info("Dataset saved to %s (%d users)", output_path, collected)


def build_collector_from_env() -> RedditCollector:
    """Instantiate a RedditCollector using environment variables."""
    client_id = os.environ["REDDIT_CLIENT_ID"]
    client_secret = os.environ["REDDIT_CLIENT_SECRET"]
    user_agent = os.environ.get("REDDIT_USER_AGENT", "LLMdeanonymization/1.0")
    return RedditCollector(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect Reddit data for the LLM deanonymization benchmark."
    )
    parser.add_argument(
        "--output",
        default="data/reddit_dataset.jsonl",
        help="Path to the output JSONL file.",
    )
    parser.add_argument(
        "--num_users",
        type=int,
        default=100,
        help="Number of anchor users to collect.",
    )
    parser.add_argument(
        "--posts_per_user",
        type=int,
        default=50,
        help="Maximum pseudonymous posts to collect per user.",
    )
    parser.add_argument(
        "--min_post_length",
        type=int,
        default=100,
        help="Minimum character length for a post to be included.",
    )
    args = parser.parse_args()

    collector = build_collector_from_env()
    collector.posts_per_user = args.posts_per_user
    collector.min_post_length = args.min_post_length
    collector.collect_dataset(
        output_path=args.output,
        num_users=args.num_users,
    )


if __name__ == "__main__":
    main()
