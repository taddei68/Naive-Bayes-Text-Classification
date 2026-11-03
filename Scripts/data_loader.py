from typing import List, Tuple

from sklearn.datasets import fetch_20newsgroups


def load_20newsgroups_data(
    subset: str = "train",
    categories=None,
    remove: Tuple[str, ...] = ("headers", "footers", "quotes"),
    random_state: int = 42,
) -> Tuple[List[str], List[int], List[str]]:
    """Load the 20 Newsgroups dataset via scikit-learn.

    This is the only place in the project where scikit-learn is used.
    The classifier itself is implemented in naive_bayes.py.
    """
    dataset = fetch_20newsgroups(
        subset=subset,
        categories=categories,
        remove=remove,
        shuffle=True,
        random_state=random_state,
    )

    return dataset.data, dataset.target, dataset.target_names
