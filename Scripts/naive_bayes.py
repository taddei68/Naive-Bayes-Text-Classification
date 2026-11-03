import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple


DEFAULT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "her", "him", "his", "i", "in", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "she", "that", "the", "their",
    "them", "they", "this", "to", "was", "we", "were", "which", "with",
    "you", "your",
}


class MultinomialNaiveBayes:
    """A simple multinomial Naive Bayes classifier for text classification.

    The model uses bag-of-words counts and Laplace smoothing.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        preprocessing: str = "cleaned",
        stopwords: set[str] | None = None,
    ):
        if preprocessing not in {"raw", "cleaned"}:
            raise ValueError("preprocessing must be 'raw' or 'cleaned'.")

        self.alpha = alpha
        self.preprocessing = preprocessing
        self.stopwords = stopwords if stopwords is not None else DEFAULT_STOPWORDS
        self.classes: List[str] = []
        self.class_priors: Dict[str, float] = {}
        self.word_counts_by_class: Dict[str, Dict[str, int]] = {}
        self.total_words_by_class: Dict[str, int] = {}
        self.vocabulary: set[str] = set()

    def _tokenize(self, text: str) -> List[str]:
        if self.preprocessing == "raw":
            return text.split()

        tokens = re.findall(r"[a-z]+", text.lower())
        tokens = [token for token in tokens if token not in self.stopwords]
        return tokens

    def fit(self, documents: Sequence[str], labels: Sequence[str]) -> None:
        if len(documents) != len(labels):
            raise ValueError("Documents and labels must have the same length.")

        self.classes = sorted(set(labels))
        self.word_counts_by_class = {cls: defaultdict(int) for cls in self.classes}
        self.total_words_by_class = {cls: 0 for cls in self.classes}
        self.vocabulary = set()

        class_counts = {cls: 0 for cls in self.classes}

        for doc, label in zip(documents, labels):
            tokens = self._tokenize(doc)
            class_counts[label] += 1
            self.vocabulary.update(tokens)

            for token in tokens:
                self.word_counts_by_class[label][token] += 1
                self.total_words_by_class[label] += 1

        n_examples = len(documents)
        self.class_priors = {
            cls: class_counts[cls] / n_examples for cls in self.classes
        }

    def _log_probability_for_class(self, document: str, cls: str) -> float:
        token_counts = Counter(self._tokenize(document))
        log_prob = math.log(self.class_priors[cls])
        vocab_size = len(self.vocabulary)

        for token, count in token_counts.items():
            token_count = self.word_counts_by_class[cls].get(token, 0)
            denominator = self.total_words_by_class[cls] + self.alpha * vocab_size
            likelihood = (token_count + self.alpha) / denominator
            log_prob += count * math.log(likelihood)

        return log_prob

    def predict(self, document: str) -> str:
        if not self.classes:
            raise ValueError("The model has not been trained yet.")

        best_class = None
        best_score = None

        for cls in self.classes:
            score = self._log_probability_for_class(document, cls)
            if best_score is None or score > best_score:
                best_score = score
                best_class = cls

        return best_class

    def predict_many(self, documents: Sequence[str]) -> List[str]:
        return [self.predict(doc) for doc in documents]

    def score(self, documents: Sequence[str], labels: Sequence[str]) -> float:
        predictions = self.predict_many(documents)
        correct = sum(int(pred == true_label) for pred, true_label in zip(predictions, labels))
        return correct / len(labels)


def tiny_training_example() -> Tuple[List[str], List[str], List[str], List[str]]:
    """Create a tiny dataset for hand-checking the algorithm before full dataset use."""
    train_docs = [
        "team wins game tonight",
        "player scores goal",
        "election vote parliament",
        "government policy law",
    ]
    train_labels = ["sports", "sports", "politics", "politics"]

    test_docs = [
        "team scores goal",
        "government election vote",
    ]
    expected_labels = ["sports", "politics"]

    return train_docs, train_labels, test_docs, expected_labels
