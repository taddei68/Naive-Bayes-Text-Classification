from Scripts.naive_bayes import MultinomialNaiveBayes, tiny_training_example
from Scripts.main import macro_metrics


def test_tiny_example_predictions_are_correct():
    train_docs, train_labels, test_docs, expected_labels = tiny_training_example()
    model = MultinomialNaiveBayes(alpha=1.0)
    model.fit(train_docs, train_labels)

    predictions = model.predict_many(test_docs)

    assert predictions == expected_labels


def test_model_score_is_reasonable():
    train_docs, train_labels, test_docs, expected_labels = tiny_training_example()
    model = MultinomialNaiveBayes(alpha=1.0)
    model.fit(train_docs, train_labels)

    score = model.score(test_docs, expected_labels)

    assert score == 1.0


def test_raw_and_cleaned_tokenization_are_different():
    raw_model = MultinomialNaiveBayes(preprocessing="raw")
    cleaned_model = MultinomialNaiveBayes(preprocessing="cleaned")

    assert raw_model._tokenize("The cat 42!") == ["The", "cat", "42!"]
    assert cleaned_model._tokenize("The cat 42!") == ["cat"]


def test_macro_metrics_are_computed_from_predictions():
    metrics = macro_metrics(
        ["sports", "sports", "politics", "politics"],
        ["sports", "politics", "politics", "politics"],
        ["sports", "politics"],
    )

    assert metrics["accuracy"] == 0.75
    assert round(metrics["macro_precision"], 4) == 0.8333
    assert metrics["macro_recall"] == 0.75
    assert round(metrics["macro_f1"], 4) == 0.7333
