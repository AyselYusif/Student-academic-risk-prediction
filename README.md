# Predicting Academic Failure Risk in Secondary Education

An end-to-end machine learning study for the **Artificial Intelligence and Machine Learning Models** course.

**Student:** Aysel Yusifova  
**Dataset:** UCI Student Performance (Portuguese language course)

## Overview

The objective is to identify students at risk of academic failure using demographic, educational and contextual features. The binary target is defined as a final grade (G3) below 10 out of 20. Earlier and final grades and selected sensitive or timing-ambiguous variables are excluded from the predictors.

## Methodology

- 649 observations and 24 selected features
- Stratified training, validation and test split (60% / 20% / 20%)
- Leakage-aware preprocessing and five-fold stratified cross-validation
- Grid search and comparison of four classifiers against a dummy baseline
- Class imbalance experiments: class weighting, bootstrap oversampling and threshold tuning
- Learning curves, feature importance, and error analysis

## Validation results

| Model | Average Precision |
|---|---:|
| Logistic Regression | 0.464 |
| Decision Tree | 0.398 |
| Random Forest | 0.393 |
| K-Nearest Neighbors | 0.391 |
| Dummy baseline | 0.154 |

![Model comparison](results/comparison.png)

The selected model is logistic regression. At the selected threshold of 0.16, its final independent test results are:

| Metric | Test result |
|---|---:|
| Average Precision | 0.333 |
| ROC-AUC | 0.753 |
| Accuracy | 0.762 |
| Precision | 0.351 |
| Recall | 0.650 |
| F1-score | 0.456 |

The model identifies 13 of 20 at-risk students in the test set, with 24 false-positive alerts. These results are exploratory and are **not** sufficient to justify deployment in educational decision-making.

![Test confusion matrix](results/confusion.png)

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── study.py
├── Student_Risk_ML_Aysel_Yusifova.ipynb
├── Student_Risk_ML_Report_Aysel_Yusifova.pdf
├── data/
│   ├── student-por.csv
│   └── student.txt
└── results/
    ├── model_comparison.csv
    ├── summary.json
    └── additional tables and figures
```

## Run locally

Open a terminal in the repository folder and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run either the Python script:

```bash
python study.py
```

or the interactive notebook:

```bash
jupyter lab
```

Open [the notebook](Student_Risk_ML_Aysel_Yusifova.ipynb) and run all cells. Results and charts are written to `results/`. The included [report](Student_Risk_ML_Report_Aysel_Yusifova.pdf) explains the methodology, experiments and limitations.

## Data source and attribution

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository.  
DOI: https://doi.org/10.24432/C5TG7T  
Dataset: https://archive.ics.uci.edu/dataset/320/student+performance  
Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The original Portuguese-language CSV and variable descriptions are distributed unchanged. The derived target and predictor subset are generated during execution.

## Academic integrity

This is a study draft prepared with AI assistance. Verify and understand the experiments, complete the group information in the notebook/report, and follow your institution's individual-work and AI disclosure requirements before submission.
