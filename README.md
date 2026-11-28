# Breast Cancer Classification with Machine Learning

A reproducible machine learning project comparing Logistic Regression, K-Nearest Neighbors (KNN), and Support Vector Machine (SVM) for binary breast cancer classification using the Wisconsin Diagnostic Breast Cancer dataset.

## Project Overview

This project implements an end-to-end supervised machine learning pipeline, including exploratory data analysis, feature standardization, model training, stratified cross-validation, held-out test evaluation, model serialization, and standalone inference.

## Dataset

The Wisconsin Diagnostic Breast Cancer dataset is available through Scikit-learn.

- Total samples: 569
- Numerical features: 30
- Malignant samples: 212
- Benign samples: 357
- Training samples: 455
- Testing samples: 114
- Missing values: 0
- Duplicate rows: 0

## Machine Learning Models

- **Logistic Regression:** Linear probabilistic classification with regularization.
- **K-Nearest Neighbors:** Distance-based classification using Euclidean distance and five neighbors.
- **Support Vector Machine:** Nonlinear classification using an RBF kernel.

## Methodology

1. Exploratory data analysis and correlation analysis.
2. Stratified 80/20 train-test split.
3. Feature standardization using StandardScaler.
4. Model training with Scikit-learn pipelines.
5. Five-fold stratified cross-validation.
6. Model selection based on malignant-class F1-score.
7. Final evaluation on the held-out test set.
8. Model serialization and standalone inference.

## Cross-Validation Results

| Model | Accuracy | F1-score | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | **0.9780** | **0.9703** | **0.9647** | **0.9959** |
| SVM | 0.9692 | 0.9583 | 0.9529 | 0.9956 |
| KNN | 0.9626 | 0.9490 | 0.9294 | 0.9882 |

![Model Comparison](results/model_comparison.png)

## Test Set Results

| Model | Accuracy | Precision | Recall | Specificity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9762 | 0.9762 | 0.9861 | 0.9762 | 0.9954 |
| SVM | 0.9825 | 0.9762 | 0.9762 | 0.9861 | 0.9762 | 0.9950 |
| KNN | 0.9561 | 0.9512 | 0.9286 | 0.9722 | 0.9398 | 0.9788 |

Precision, recall, and F1-score treat malignant tumors as the positive class.

### Confusion Matrices

![Confusion Matrices](results/confusion_matrices.png)

### ROC Curves

![ROC Curves](results/roc_curves.png)

## Best Model: Logistic Regression

Logistic Regression was selected based on cross-validation F1-score before evaluating the held-out test set.

- Test Accuracy: 98.25%
- Test F1-score: 97.62%
- Test ROC-AUC: 0.9954
- Correct predictions: 112 out of 114
- Serialized model size: approximately 3 KB

### Model Interpretability

![Logistic Regression Coefficients](results/logistic_regression_coefficients.png)

## Installation

```bash
git clone https://github.com/yungweiwang/breast-cancer-classification.git
cd breast-cancer-classification

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Run Inference

```bash
python predict.py
```

Example output:

```text
Breast Cancer Classification Demo

Model: Logistic Regression
Prediction: Malignant
Actual: Malignant

Estimated Class Probabilities:
  Malignant: 100.0000%
  Benign: 0.0000%
```

The displayed probabilities are rounded model estimates, not guarantees of diagnostic correctness.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Git and GitHub

## Key Learning Outcomes

- Binary classification
- Feature standardization
- Data leakage prevention
- Stratified cross-validation
- Distance-based learning
- Kernel methods
- Classification metrics
- Model interpretability
- Model serialization
- Object-oriented inference
- Reproducible machine learning workflows

## Limitations

This project uses a relatively small benchmark dataset. Hyperparameter optimization, probability calibration, external validation, and clinical validation were not performed.

## Disclaimer

This project is intended exclusively for educational and machine learning research purposes. It is not a clinical diagnostic tool and should not be used to make medical decisions.