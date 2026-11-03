# Naïve Bayes Text Classification Report

## Summary

This project implements a multinomial Naïve Bayes classifier for text classification. The aim was to build a simple model from scratch, train it on labelled text data, and evaluate its performance in a clear and understandable way. The model uses a bag-of-words approach, where the words in a document are counted and used to estimate the probability that the document belongs to each class. The class with the highest probability is chosen as the prediction.

Naïve Bayes is a useful model for this kind of task because it is simple, interpretable, and effective for many text classification problems. It does, however, make a simplifying assumption that words are independent given the class label, which is not always realistic in natural language. Even so, it remains a strong introductory model for understanding probabilistic classification.

## Methods

The implementation follows a standard Naïve Bayes workflow. The word counts for each class are computed from the selected token representation. The prior probability of each class is then estimated from the training data, followed by the word likelihoods. Laplace smoothing is applied to avoid zero-probability problems. Finally, the classifier predicts the class with the highest posterior probability for each document.

Two preprocessing conditions are compared. In the raw condition, documents are split on whitespace and capitalization, punctuation, and numbers are preserved. In the cleaned condition, text is lowercased, punctuation and numbers are removed, and common stopwords are excluded. The experiments use configurable test-set sizes of 10%, 20%, and 30%. Accuracy, macro precision, macro recall, and macro F1 are reported.

Before evaluating on the full dataset, the model was tested on a small hand-check example. This was important because it allowed the code to be validated manually and ensured that the logic was correct before moving to a larger dataset.

## Results and discussion

The small verification example produced the expected predictions, which confirmed that the classifier was working correctly on simple examples. The experiment matrix produced the following results. The test size refers to the proportion held out from the loaded training portion of the 20 Newsgroups dataset.

| Text representation | Test size | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Raw | 0.1 | 0.4576 | 0.6596 | 0.4465 | 0.4433 |
| Raw | 0.2 | 0.4397 | 0.6352 | 0.4280 | 0.4206 |
| Raw | 0.3 | 0.4312 | 0.6357 | 0.4190 | 0.4108 |
| Cleaned | 0.1 | 0.6802 | 0.6877 | 0.6683 | 0.6524 |
| Cleaned | 0.2 | 0.6571 | 0.7067 | 0.6442 | 0.6300 |
| Cleaned | 0.3 | 0.6404 | 0.6804 | 0.6269 | 0.6113 |

The corresponding trend curves are shown below.

![Performance trend curves](../Output/experiment_trends.png)

The cleaned representation performed substantially better than the raw representation for every test size. At a 20% test size, for example, accuracy increased from 0.4397 to 0.6571, while macro recall increased from 0.4280 to 0.6442 and macro F1 from 0.4206 to 0.6300. This suggests that lowercasing, removing punctuation and numbers, and removing stopwords reduced noise and vocabulary fragmentation for this dataset. It does not prove that cleaning is always better, since some tasks may contain useful information in punctuation, numbers, or capitalization.

For both representations, accuracy, recall, and F1 decreased as the test size increased. This is consistent with the training set becoming smaller, but the explanation is not exclusively reduced training quality. Different test sizes also produce different held-out documents, even though the split is stratified, so sampling variation may contribute to the trend. In addition, the current experiment uses one fixed random seed; several seeds would be needed to estimate split sensitivity more robustly.

Precision behaves differently. For raw text it is nearly stable between test sizes 0.2 and 0.3, while for cleaned text it increases from 0.6877 at 0.1 to 0.7067 at 0.2 before falling to 0.6804 at 0.3. This is not contradictory because precision measures the reliability of positive predictions, whereas recall measures how many actual documents from a class are found. The increase may reflect the particular test documents and class predictions in that split. It should therefore be described as split-dependent variation rather than evidence that larger test sets generally improve precision.

The task remains challenging because there are 20 classes and the model does not consider word order or context. It also relies on the naïve independence assumption, which is a simplification of language. Despite these limitations, the cleaned model clearly outperformed the raw model in this experiment.

The project also shows that even a relatively simple model can still be useful in practice. It is easy to implement, easy to explain, and gives a clear foundation for more advanced text classification methods.

## Code structure

The project is organised into a few small Python files. One file contains the Naïve Bayes model itself, another handles the dataset loading, and the main script connects the steps together. This structure keeps the code readable and makes it easier to explain the workflow clearly.

## Installation and execution

The project requires Python and the packages listed in `requirements.txt`. From the project root, install the dependencies with:

```powershell
pip install -r requirements.txt
```

Run the complete pipeline with:

```powershell
python Scripts/main.py
```

The script first runs the small verification example and then evaluates raw and cleaned text with test-set proportions of 10%, 20%, and 30%. It prints accuracy, macro precision, macro recall, and macro F1 for each experiment. The 20 Newsgroups dataset is loaded through scikit-learn and may require internet access on the first run. The trend plot is saved as `Output/experiment_trends.png`.

The tests can be run with:

```powershell
pytest
```

## Final conclusion

This project shows how a simple Naïve Bayes classifier can be implemented from scratch and applied to text classification. The model was tested on a small example and then evaluated under raw and cleaned text conditions on the 20 Newsgroups dataset. Cleaning produced substantially better results in every tested split, with the highest accuracy of 0.6802 for a 10% test size. Accuracy, recall, and F1 decreased as the test size increased, although this pattern is influenced by both the smaller training set and the different held-out documents. The results demonstrate the basic principles behind text-based machine learning while also showing why preprocessing and experimental design matter.
