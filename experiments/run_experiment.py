"""
run_experiment.py
-----------------
Main entry point for running deanonymization experiments.

Loads a configuration YAML, reads the dataset, runs the specified attribution
method (LLM or classical baseline), and saves results to JSON.

Usage
-----
    python experiments/run_experiment.py \\
        --config experiments/configs/small_scale.yaml \\
        --data data/reddit_dataset.jsonl \\
        --output results/small_scale_results.json

    # Run all experiment configs at once
    python experiments/run_experiment.py \\
        --config experiments/configs/ \\
        --data data/reddit_dataset.jsonl \\
        --output results/
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import random
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("experiment")

# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset(path: str) -> list[dict]:
    """Load a JSONL dataset produced by data_collector.py."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    logger.info("Loaded %d users from %s", len(records), path)
    return records


def build_experiment_samples(
    dataset: list[dict],
    num_candidates: int,
    posts_per_candidate: int,
    num_queries: int,
    seed: int = 42,
) -> list[dict]:
    """
    Build a list of experiment samples from the dataset.

    Each sample has:
      - query_post: the anonymous post to identify
      - true_author: the ground-truth author ID
      - candidates: dict of candidate_id -> list of sample posts

    The true author is always included in the candidates. The remaining
    candidates are sampled at random from other users in the dataset.

    Parameters
    ----------
    dataset : list[dict]
        List of user records (from load_dataset).
    num_candidates : int
        Total number of candidates per query (including true author).
    posts_per_candidate : int
        Number of sample posts to provide per candidate.
    num_queries : int
        Number of queries to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list[dict]
        List of experiment samples.
    """
    rng = random.Random(seed)
    eligible = [
        u for u in dataset
        if len(u.get("pseudonymous_posts", [])) >= posts_per_candidate + 1
    ]
    if len(eligible) < num_candidates:
        raise ValueError(
            f"Not enough eligible users ({len(eligible)}) for "
            f"num_candidates={num_candidates}. Reduce num_candidates or collect more data."
        )

    samples = []
    query_users = rng.sample(eligible, min(num_queries, len(eligible)))

    for user in query_users:
        posts = user["pseudonymous_posts"]
        rng.shuffle(posts)
        # First post is the query; rest are sample posts for this candidate
        query_post_text = posts[0].get("body", "")
        sample_posts_for_true = [p.get("body", "") for p in posts[1 : posts_per_candidate + 1]]

        # Sample other candidates
        other_users = rng.sample(
            [u for u in eligible if u["username"] != user["username"]],
            num_candidates - 1,
        )

        candidates: dict[str, list[str]] = {
            user["username"]: sample_posts_for_true
        }
        for other in other_users:
            other_posts = other["pseudonymous_posts"]
            rng.shuffle(other_posts)
            candidates[other["username"]] = [
                p.get("body", "") for p in other_posts[:posts_per_candidate]
            ]

        samples.append({
            "query_post": query_post_text,
            "true_author": user["username"],
            "candidates": candidates,
        })

    return samples


# ---------------------------------------------------------------------------
# Attribution methods
# ---------------------------------------------------------------------------

def run_llm_method(
    samples: list[dict],
    model: str,
    batch_size: int,
    max_posts_per_candidate: int,
    max_chars_per_post: int,
) -> list[list[tuple[str, float]]]:
    """Run the LLM-based attribution method on experiment samples."""
    from src.deanonymizer import LLMDeanonymizer

    deanonymizer = LLMDeanonymizer(
        model=model,
        batch_size=batch_size,
        max_posts_per_candidate=max_posts_per_candidate,
        max_chars_per_post=max_chars_per_post,
    )

    predictions = []
    for i, sample in enumerate(samples):
        logger.info("LLM attribution: query %d/%d", i + 1, len(samples))
        ranked = deanonymizer.rank_candidates(
            query_post=sample["query_post"],
            candidates=sample["candidates"],
        )
        predictions.append(ranked)
        time.sleep(0.5)  # Avoid rate limits
    return predictions


def run_tfidf_method(samples: list[dict]) -> list[list[tuple[str, float]]]:
    """Run TF-IDF cosine similarity baseline."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    predictions = []
    for sample in samples:
        query = sample["query_post"]
        candidates = sample["candidates"]
        cids = list(candidates.keys())
        # Concatenate all sample posts per candidate into one document
        candidate_docs = [" ".join(candidates[cid]) for cid in cids]
        all_docs = [query] + candidate_docs
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        try:
            tfidf_matrix = vectorizer.fit_transform(all_docs)
        except ValueError:
            predictions.append([(cid, 0.0) for cid in cids])
            continue
        query_vec = tfidf_matrix[0]
        candidate_vecs = tfidf_matrix[1:]
        sims = cosine_similarity(query_vec, candidate_vecs)[0]
        ranked = sorted(zip(cids, sims.tolist()), key=lambda x: x[1], reverse=True)
        predictions.append(ranked)
    return predictions


def run_svm_method(samples: list[dict]) -> list[list[tuple[str, float]]]:
    """Run character n-gram + SVM baseline (leave-one-out per query)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    import numpy as np

    predictions = []
    for sample in samples:
        query = sample["query_post"]
        candidates = sample["candidates"]
        cids = list(candidates.keys())

        texts: list[str] = []
        labels: list[str] = []
        for cid in cids:
            for post in candidates[cid]:
                texts.append(post)
                labels.append(cid)

        if len(set(labels)) < 2:
            predictions.append([(cid, 0.0) for cid in cids])
            continue

        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        try:
            X_train = vectorizer.fit_transform(texts)
            clf = LinearSVC(C=1.0, max_iter=5000)
            clf.fit(X_train, labels)
            X_query = vectorizer.transform([query])
            scores = clf.decision_function(X_query)[0]
            cid_score_map = dict(zip(clf.classes_, scores.tolist()))
            ranked = sorted(cids, key=lambda c: cid_score_map.get(c, 0.0), reverse=True)
            predictions.append([(cid, cid_score_map.get(cid, 0.0)) for cid in ranked])
        except Exception as exc:
            logger.warning("SVM failed for a sample: %s", exc)
            predictions.append([(cid, 0.0) for cid in cids])
    return predictions


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(config: dict, data_path: str, output_path: str) -> dict:
    """
    Execute a single experiment defined by a config dict.

    Returns the results dict (also saved to output_path).
    """
    from src.evaluator import AttributionEvaluator, EvaluationResult

    logger.info("Running experiment: %s", config.get("name", "unnamed"))

    dataset = load_dataset(data_path)
    samples = build_experiment_samples(
        dataset=dataset,
        num_candidates=config.get("num_candidates", 10),
        posts_per_candidate=config.get("posts_per_candidate", 10),
        num_queries=config.get("num_queries", 100),
        seed=config.get("seed", 42),
    )

    method = config.get("method", "tfidf")
    logger.info("Method: %s | Candidates: %d | Queries: %d",
                method, config.get("num_candidates", 10), len(samples))

    if method in ("gpt-4", "gpt-4-turbo", "gpt-3.5-turbo", "llm"):
        model_name = config.get("model", "gpt-4-turbo") if method == "llm" else method
        predictions = run_llm_method(
            samples=samples,
            model=model_name,
            batch_size=config.get("batch_size", 20),
            max_posts_per_candidate=config.get("max_posts_per_candidate", 3),
            max_chars_per_post=config.get("max_chars_per_post", 500),
        )
    elif method == "svm":
        predictions = run_svm_method(samples)
    else:
        predictions = run_tfidf_method(samples)

    true_labels = [s["true_author"] for s in samples]
    evaluator = AttributionEvaluator()
    metrics = evaluator.evaluate(true_labels, predictions)
    per_query = evaluator.evaluate_per_query(true_labels, predictions)

    results = {
        "config": config,
        "num_samples": len(samples),
        "metrics": metrics.to_dict(),
        "per_query": per_query,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Results:\n%s", metrics)
    logger.info("Saved to %s", output_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM deanonymization experiments."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a YAML config file, or a directory containing YAML configs.",
    )
    parser.add_argument(
        "--data",
        default="data/reddit_dataset.jsonl",
        help="Path to the JSONL dataset file.",
    )
    parser.add_argument(
        "--output",
        default="results/",
        help="Path to the output JSON file or directory.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.is_dir():
        config_files = sorted(config_path.glob("*.yaml")) + sorted(config_path.glob("*.yml"))
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        for cfg_file in config_files:
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            out_file = output_dir / (cfg_file.stem + "_results.json")
            run_experiment(cfg, args.data, str(out_file))
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        run_experiment(cfg, args.data, args.output)


if __name__ == "__main__":
    main()
