# Naïve Bayes Text Classification

This project implements a multinomial Naïve Bayes text classifier from scratch
and evaluates it on the 20 Newsgroups dataset. It compares raw text with
cleaned text using stratified train/test splits of 10%, 20%, and 30%, and
reports accuracy, macro precision, macro recall, and macro F1.

The classifier uses bag-of-words counts, class priors, and Laplace smoothing.
The experiment also saves a plot comparing the evaluation metrics.

## Requirements

- Python 3.10 or later
- scikit-learn, for loading the 20 Newsgroups dataset and creating train/test
  splits
- matplotlib, for saving the experiment plot
- pytest, for running the tests

Install the Python dependencies from the project root:

```powershell
python -m pip install -r requirements.txt
```

## Run the project

From the project root, run:

```powershell
python Scripts\main.py
```

The script first runs a small verification example, then downloads and
evaluates the 20 Newsgroups dataset. The dataset may require an internet
connection the first time it is fetched. Results are printed in the terminal,
and the trend plot is saved to `Output/experiment_trends.png`.

Run the tests with:

```powershell
python -m pytest
```

## Project structure

- `Scripts/` — classifier, dataset loader, experiment entry point, and tests
- `Documents/` — project report
- `Input/` — assignment description
- `Output/` — generated experiment plot
- `requirements.txt` — Python dependencies
