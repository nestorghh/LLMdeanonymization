"""Tests for src/stylometry.py"""

import numpy as np
import pytest
from src.stylometry import (
    extract_features,
    features_to_vector,
    CharNgramVectorizer,
    SVMAuthorClassifier,
)


class TestExtractFeatures:
    def test_returns_dict(self):
        text = "Hello world. This is a test sentence."
        features = extract_features(text)
        assert isinstance(features, dict)
        assert len(features) > 0

    def test_num_words_positive(self):
        text = "Hello world. This is a test sentence."
        features = extract_features(text)
        assert features["num_words"] > 0

    def test_empty_text(self):
        features = extract_features("")
        assert features["num_words"] == 0
        assert features["avg_sentence_length"] == 0.0

    def test_type_token_ratio_range(self):
        text = "the cat sat on the mat the cat"
        features = extract_features(text)
        assert 0.0 <= features["type_token_ratio"] <= 1.0

    def test_uppercase_ratio_all_caps(self):
        text = "HELLO WORLD"
        features = extract_features(text)
        assert features["uppercase_ratio"] == pytest.approx(1.0)

    def test_uppercase_ratio_all_lower(self):
        text = "hello world"
        features = extract_features(text)
        assert features["uppercase_ratio"] == pytest.approx(0.0)

    def test_function_word_ratio_range(self):
        text = "I am a student at the university and I love learning."
        features = extract_features(text)
        assert 0.0 <= features["function_word_ratio"] <= 1.0

    def test_avg_word_length_positive(self):
        text = "This is a test of word length calculation."
        features = extract_features(text)
        assert features["avg_word_length"] > 0

    def test_period_frequency(self):
        text = "One sentence. Two sentences. Three sentences."
        features = extract_features(text)
        assert features["freq_period"] > 0

    def test_different_texts_differ(self):
        text1 = "I love machine learning and deep neural networks!!!"
        text2 = "The economic situation in developing countries is complex."
        f1 = extract_features(text1)
        f2 = extract_features(text2)
        # At least one feature should differ between these very different texts
        assert f1 != f2

    def test_num_paragraphs(self):
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        features = extract_features(text)
        assert features["num_paragraphs"] == 3


class TestFeaturesToVector:
    def test_output_shape(self):
        text = "Hello world. This is a test."
        features = extract_features(text)
        feature_names = list(features.keys())
        vector = features_to_vector(features, feature_names)
        assert vector.shape == (len(feature_names),)

    def test_missing_keys_default_zero(self):
        features = {"a": 1.0, "b": 2.0}
        feature_names = ["a", "b", "c"]  # c is missing
        vector = features_to_vector(features, feature_names)
        assert vector[2] == 0.0

    def test_values_match(self):
        features = {"x": 0.5, "y": 1.5}
        feature_names = ["x", "y"]
        vector = features_to_vector(features, feature_names)
        assert vector[0] == pytest.approx(0.5)
        assert vector[1] == pytest.approx(1.5)


class TestCharNgramVectorizer:
    def test_fit_transform(self):
        texts = [
            "Hello world, this is a test.",
            "Another sample text for testing.",
            "A third document with different words.",
        ]
        vectorizer = CharNgramVectorizer()
        X = vectorizer.fit_transform(texts)
        assert X.shape[0] == 3
        assert X.shape[1] > 0

    def test_transform_before_fit_raises(self):
        vectorizer = CharNgramVectorizer()
        with pytest.raises(RuntimeError):
            vectorizer.transform(["test"])

    def test_fit_then_transform(self):
        train = ["Hello world.", "Another text."]
        test = ["Hello again."]
        vectorizer = CharNgramVectorizer()
        vectorizer.fit(train)
        X_test = vectorizer.transform(test)
        assert X_test.shape[0] == 1


class TestSVMAuthorClassifier:
    def test_fit_predict(self):
        texts = [
            "I love programming in Python.",
            "Python is my favourite language.",
            "The stock market fell today.",
            "Investors are worried about inflation.",
        ]
        labels = ["alice", "alice", "bob", "bob"]
        clf = SVMAuthorClassifier()
        clf.fit(texts, labels)
        preds = clf.predict(["I write code every day."])
        assert preds[0] in ["alice", "bob"]

    def test_predict_returns_list(self):
        texts = ["Text one.", "Text two.", "Text three.", "Text four."]
        labels = ["a", "a", "b", "b"]
        clf = SVMAuthorClassifier()
        clf.fit(texts, labels)
        result = clf.predict(["Some text.", "Another text."])
        assert isinstance(result, list)
        assert len(result) == 2

    def test_decision_scores_shape(self):
        texts = ["Text one.", "Text two.", "Text three.", "Text four."]
        labels = ["a", "a", "b", "b"]
        clf = SVMAuthorClassifier()
        clf.fit(texts, labels)
        scores = clf.decision_scores(["Query text."])
        assert scores.ndim in (1, 2)
