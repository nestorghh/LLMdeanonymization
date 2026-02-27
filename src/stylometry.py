"""
stylometry.py
-------------
Classical stylometric feature extraction for the baseline author-attribution
experiments described in the paper.

The paper compares its LLM-based approach against three classical baselines:
  1. TF-IDF character n-gram vectors + cosine similarity
  2. Character n-gram + Linear SVM classifier
  3. BERT sentence embeddings + cosine similarity

This module provides:
  - ``extract_features(text)``  – returns a dict of hand-crafted features
  - ``TFIDFVectorizer``         – thin wrapper for sklearn TfidfVectorizer
  - ``BERTEmbedder``            – BERT sentence embeddings via HuggingFace

All feature extractors return numpy arrays suitable for sklearn pipelines.
"""

from __future__ import annotations

import re
import string
from typing import Sequence

import numpy as np

try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk import pos_tag

    # Download required NLTK data on first use
    for _resource in ("punkt", "punkt_tab", "averaged_perceptron_tagger",
                       "averaged_perceptron_tagger_eng", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{_resource}")
        except LookupError:
            try:
                nltk.download(_resource, quiet=True)
            except Exception:
                pass
    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTFIDF
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Hand-crafted stylometric features
# ---------------------------------------------------------------------------

_FUNCTION_WORDS = frozenset([
    "the", "a", "an", "and", "but", "or", "nor", "for", "yet", "so",
    "although", "because", "since", "while", "if", "when", "where",
    "although", "however", "therefore", "thus", "hence", "moreover",
    "furthermore", "nevertheless", "nonetheless", "accordingly", "consequently",
    "i", "me", "my", "myself", "we", "our", "you", "your", "he", "she",
    "they", "it", "its", "this", "that", "these", "those",
    "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "must", "shall", "can",
])


def extract_features(text: str) -> dict[str, float]:
    """
    Extract a dictionary of hand-crafted stylometric features from a text.

    Features include sentence statistics, punctuation patterns, function word
    ratios, and POS tag distributions.

    Parameters
    ----------
    text : str
        Input text to analyse.

    Returns
    -------
    dict[str, float]
        Feature name → feature value.
    """
    features: dict[str, float] = {}

    # --- Sentence-level statistics ---
    if _NLTK_AVAILABLE:
        try:
            sentences = sent_tokenize(text)
        except Exception:
            sentences = text.split(". ")
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
    else:
        sentences = text.split(". ")
        tokens = text.split()

    words = [t for t in tokens if t.isalpha()]
    sent_lengths = [len(s.split()) for s in sentences] if sentences else [0]

    features["num_sentences"] = len(sentences)
    features["num_words"] = len(words)
    features["avg_sentence_length"] = float(np.mean(sent_lengths)) if sent_lengths else 0.0
    features["std_sentence_length"] = float(np.std(sent_lengths)) if sent_lengths else 0.0
    features["avg_word_length"] = (
        float(np.mean([len(w) for w in words])) if words else 0.0
    )

    # --- Punctuation features ---
    for punct, name in [
        (".", "period"), (",", "comma"), ("!", "exclamation"),
        ("?", "question"), (";", "semicolon"), (":", "colon"),
        ("...", "ellipsis"),
    ]:
        features[f"freq_{name}"] = text.count(punct) / max(len(text), 1)

    # --- Capitalisation ---
    alpha_chars = [c for c in text if c.isalpha()]
    features["uppercase_ratio"] = (
        sum(1 for c in alpha_chars if c.isupper()) / max(len(alpha_chars), 1)
    )

    # --- Function word ratio ---
    lower_words = [w.lower() for w in words]
    features["function_word_ratio"] = (
        sum(1 for w in lower_words if w in _FUNCTION_WORDS) / max(len(lower_words), 1)
    )

    # --- Vocabulary richness (type-token ratio) ---
    features["type_token_ratio"] = (
        len(set(lower_words)) / max(len(lower_words), 1)
    )

    # --- POS tag ratios ---
    if _NLTK_AVAILABLE and words:
        try:
            tagged = pos_tag(words)
            pos_counts: dict[str, int] = {}
            for _, tag in tagged:
                coarse = tag[:2]
                pos_counts[coarse] = pos_counts.get(coarse, 0) + 1
            for pos in ("NN", "VB", "JJ", "RB", "PR", "DT", "IN"):
                features[f"pos_ratio_{pos}"] = pos_counts.get(pos, 0) / max(len(tagged), 1)
        except Exception:
            pass

    # --- Digit usage ---
    features["digit_ratio"] = sum(1 for c in text if c.isdigit()) / max(len(text), 1)

    # --- Average paragraphs ---
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    features["num_paragraphs"] = len(paragraphs)

    return features


def features_to_vector(features: dict[str, float], feature_names: list[str]) -> np.ndarray:
    """Convert a features dict to a fixed-length numpy vector."""
    return np.array([features.get(name, 0.0) for name in feature_names], dtype=np.float64)


# ---------------------------------------------------------------------------
# TF-IDF character n-gram baseline
# ---------------------------------------------------------------------------

class CharNgramVectorizer:
    """
    TF-IDF character n-gram vectorizer.

    Implements the first and second classical baselines from the paper:
    TF-IDF character n-gram vectors (for cosine similarity) and the feature
    representation for a Linear SVM classifier.

    Parameters
    ----------
    analyzer : str
        'char' or 'char_wb' (char_wb pads tokens with whitespace).
    ngram_range : tuple[int, int]
        Character n-gram range, e.g. (2, 4).
    max_features : int
        Maximum number of features.
    """

    def __init__(
        self,
        analyzer: str = "char_wb",
        ngram_range: tuple[int, int] = (2, 4),
        max_features: int = 50_000,
    ) -> None:
        if not _SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for CharNgramVectorizer.")
        self.vectorizer = _SklearnTFIDF(
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> "CharNgramVectorizer":
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def transform(self, texts: Sequence[str]):
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts: Sequence[str]):
        self._fitted = True
        return self.vectorizer.fit_transform(texts)


class SVMAuthorClassifier:
    """
    Linear SVM author attribution classifier (baseline 2 from the paper).

    Parameters
    ----------
    ngram_range : tuple[int, int]
        Character n-gram range.
    max_features : int
        Maximum TF-IDF features.
    C : float
        SVM regularisation parameter.
    """

    def __init__(
        self,
        ngram_range: tuple[int, int] = (2, 4),
        max_features: int = 50_000,
        C: float = 1.0,
    ) -> None:
        if not _SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for SVMAuthorClassifier.")
        self.pipeline = Pipeline([
            ("tfidf", _SklearnTFIDF(
                analyzer="char_wb",
                ngram_range=ngram_range,
                max_features=max_features,
                sublinear_tf=True,
            )),
            ("clf", LinearSVC(C=C, max_iter=5000)),
        ])
        self.label_encoder = LabelEncoder()

    def fit(self, texts: list[str], labels: list[str]) -> "SVMAuthorClassifier":
        y = self.label_encoder.fit_transform(labels)
        self.pipeline.fit(texts, y)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        y_pred = self.pipeline.predict(texts)
        return list(self.label_encoder.inverse_transform(y_pred))

    def decision_scores(self, texts: list[str]) -> np.ndarray:
        """Return raw decision function scores for ranking (shape: n_samples × n_classes)."""
        return self.pipeline.decision_function(texts)


# ---------------------------------------------------------------------------
# BERT embedding baseline
# ---------------------------------------------------------------------------

class BERTEmbedder:
    """
    BERT sentence embeddings for author attribution (baseline 3 from the paper).

    Uses mean-pooling over the last hidden state as the sentence representation.

    Parameters
    ----------
    model_name : str
        HuggingFace model name, e.g. 'bert-base-uncased'.
    device : str
        'cpu' or 'cuda'.
    batch_size : int
        Inference batch size.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        if not _TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers and torch are required for BERTEmbedder.")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of texts to BERT embeddings.

        Returns
        -------
        np.ndarray
            Shape: (len(texts), hidden_size)
        """
        import torch as _torch
        all_embeddings = []
        with _torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                outputs = self.model(**encoded)
                # Mean-pool last hidden state (ignoring padding)
                attention_mask = encoded["attention_mask"].unsqueeze(-1).float()
                embeddings = (outputs.last_hidden_state * attention_mask).sum(1)
                embeddings = embeddings / attention_mask.sum(1).clamp(min=1e-9)
                all_embeddings.append(embeddings.cpu().numpy())
        return np.vstack(all_embeddings)
