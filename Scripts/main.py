import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

try:
    from .data_loader import load_20newsgroups_data
    from .naive_bayes import MultinomialNaiveBayes, tiny_training_example
except ImportError:
    from data_loader import load_20newsgroups_data
    from naive_bayes import MultinomialNaiveBayes, tiny_training_example


def run_tiny_example() -> None:
    train_docs, train_labels, test_docs, expected_labels = tiny_training_example()
    model = MultinomialNaiveBayes(alpha=1.0)
    model.fit(train_docs, train_labels)

    predictions = model.predict_many(test_docs)
    print("Tiny example predictions:")
    for doc, pred, expected in zip(test_docs, predictions, expected_labels):
        print(f"  Document: {doc}")
        print(f"  Predicted: {pred} | Expected: {expected}")
        print()


def macro_metrics(true_labels, predicted_labels, classes):
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for cls in classes:
        true_positive = sum(
            int(true_label == cls and predicted_label == cls)
            for true_label, predicted_label in zip(true_labels, predicted_labels)
        )
        false_positive = sum(
            int(true_label != cls and predicted_label == cls)
            for true_label, predicted_label in zip(true_labels, predicted_labels)
        )
        false_negative = sum(
            int(true_label == cls and predicted_label != cls)
            for true_label, predicted_label in zip(true_labels, predicted_labels)
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": sum(
            int(true_label == predicted_label)
            for true_label, predicted_label in zip(true_labels, predicted_labels)
        ) / len(true_labels),
        "macro_precision": sum(precision_scores) / len(classes),
        "macro_recall": sum(recall_scores) / len(classes),
        "macro_f1": sum(f1_scores) / len(classes),
    }


def run_experiment(
    documents,
    labels,
    classes,
    preprocessing: str = "cleaned",
    test_size: float = 0.2,
    random_state: int = 42,
):
    X_train, X_test, y_train, y_test = train_test_split(
        documents,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    model = MultinomialNaiveBayes(alpha=1.0, preprocessing=preprocessing)
    model.fit(X_train, y_train)
    predictions = model.predict_many(X_test)
    return macro_metrics(y_test, predictions, classes)


def run_full_dataset() -> None:
    X, y, target_names = load_20newsgroups_data(subset="train")
    labels = [target_names[idx] for idx in y]
    results = []

    print("20 Newsgroups experiments")
    for preprocessing in ["raw", "cleaned"]:
        for test_size in [0.1, 0.2, 0.3]:
            metrics = run_experiment(
                X,
                labels,
                target_names,
                preprocessing=preprocessing,
                test_size=test_size,
                random_state=42,
            )
            results.append(
                {
                    "preprocessing": preprocessing,
                    "test_size": test_size,
                    **metrics,
                }
            )
            print(
                f"{preprocessing:7} | test_size={test_size:.1f} | "
                f"accuracy={metrics['accuracy']:.4f} | "
                f"precision={metrics['macro_precision']:.4f} | "
                f"recall={metrics['macro_recall']:.4f} | "
                f"F1={metrics['macro_f1']:.4f}"
            )

    plot_experiment_results(results)


def plot_experiment_results(results, output_path="Output/experiment_trends.png") -> None:
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro precision"),
        ("macro_recall", "Macro recall"),
        ("macro_f1", "Macro F1"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.ravel()

    for axis, (metric_key, metric_label) in zip(axes, metrics):
        for preprocessing, color in [("raw", "tab:orange"), ("cleaned", "tab:blue")]:
            points = [
                result for result in results
                if result["preprocessing"] == preprocessing
            ]
            points.sort(key=lambda result: result["test_size"])
            axis.plot(
                [point["test_size"] for point in points],
                [point[metric_key] for point in points],
                marker="o",
                label=preprocessing.capitalize(),
                color=color,
            )

        axis.set_title(metric_label)
        axis.set_xlabel("Test-set proportion")
        axis.set_ylabel("Score")
        axis.set_ylim(0, 1)
        axis.grid(True, alpha=0.3)
        axis.legend()

    figure.suptitle("20 Newsgroups performance by test-set size")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved trend curves to {output_path}")


if __name__ == "__main__":
    print("Running tiny verification example first...")
    run_tiny_example()

    print("\nRunning full dataset example...")
    run_full_dataset()
