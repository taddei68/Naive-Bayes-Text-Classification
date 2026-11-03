# Naïve Bayes Text Classification

## Task

In this assignment you will implement and evaluate a Naïve Bayes classifier from scratch.

## Implementation

Build a Multinomial Naïve Bayes classifier without using existing libraries (no `sklearn.naive_bayes.MultinomialNB`).

Your model should support Laplace smoothing and would probably benefit from using log-probabilities for numerical stability.

## Dataset

Use the 20 Newsgroups dataset (available through scikit-learn’s dataset loader).

Perform news categorization: predict the newsgroup (topic) of a given document.

You may use all categories or start with just two (e.g. `sci.space` vs `rec.sport.hockey`) to make things simpler.

## Experiments

Train and evaluate your classifier on the dataset.

Investigate how the choice of train/validation split affects performance.

Run experiments with both:

- Raw text (no preprocessing)
- Cleaned text (lowercasing, removing punctuation/numbers, removing stopwords)

## Analysis

Report and compare results:

- Accuracy (and optionally precision/recall/F1) on the test set.
- Differences between raw vs cleaned text.

Discuss:

- Why does cleaning matter?
- How sensitive is your model to the train/validation split?

## Deliverables

- Code: a runnable script or notebook with your implementation.
- Short report
