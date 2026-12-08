# Titanic Survival Prediction

A machine-learning model that predicts whether a passenger on the RMS Titanic
survived, built with scikit-learn from the Kaggle "Titanic - Machine Learning
from Disaster" dataset.

## Overview

- **Task:** binary classification (`0` = died, `1` = survived)
- **Data:** `train.csv` (891 passengers, labelled), `test.csv` (418 passengers)
- **Best model:** Logistic Regression (`C=10.0`), tuned with `GridSearchCV`
- **Validation accuracy:** 0.8436 (80/20 stratified split, `random_state=42`)
- **Output:** `predictions.csv` with columns `PassengerId,Survived`

## Files in this folder

| File | Description |
|---|---|
| `titanic_model.py` | Reproducible training, evaluation, and prediction script |
| `train.csv` | Training data with the `Survived` target |
| `test.csv` | Test data to predict |
| `gender_submission.csv` | Kaggle example submission (reference only) |
| `predictions.csv` | Generated submission (418 rows) |
| `requirements.txt` | Pinned Python dependencies |
| `README.md` | This file |

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

From this folder:

```bash
python titanic_model.py
```

The script:

1. Loads and inspects `train.csv` / `test.csv` (shapes, columns, dtypes,
   missing values).
2. Engineers features and fits all preprocessing **inside a pipeline** so
   imputers and encoders are learned from training data only.
3. Compares Logistic Regression, Random Forest, and Gradient Boosting on a
   stratified 80/20 validation split plus 5-fold cross-validation.
4. Tunes the best model with a small `GridSearchCV` and retrains it on the full
   training set.
5. Predicts `test.csv` and writes `predictions.csv`.

## Preprocessing and features

- **Age:** filled with the median grouped by `Pclass` and `Sex` (global median
  fallback).
- **Embarked:** filled with the training-set mode.
- **Fare:** the single missing test value filled with the median fare of that
  `Pclass`.
- **Title:** extracted from `Name`, grouped into `Mr`, `Mrs`, `Miss`, `Master`,
  `Rare`.
- **FamilySize:** `SibSp + Parch + 1`.
- **IsAlone:** 1 when `FamilySize == 1`.
- **HasCabin:** 1 when `Cabin` is present (the raw column is mostly empty).
- **Encoding:** one-hot encoding for `Sex`, `Embarked`, and `Title`;
  `StandardScaler` for numeric features.
- **Dropped from features:** `PassengerId` (kept only for the submission),
  `Name`, `Ticket`, `Cabin`.

## Results

| Model | Accuracy | Precision | Recall | F1 | 5-fold CV Accuracy |
|---|---|---|---|---|---|
| **Logistic Regression (tuned)** | **0.8436** | **0.8060** | **0.7826** | **0.7941** | 0.8294 ± 0.0099 |
| Random Forest | 0.7989 | 0.7463 | 0.7246 | 0.7353 | 0.8193 ± 0.0068 |
| Gradient Boosting | 0.8156 | 0.8214 | 0.6667 | 0.7360 | 0.8339 ± 0.0192 |

## Reproducibility

- `random_state=42` is set for the split, models, and cross-validation, and
  NumPy/Python seeds are fixed.
- Imputation statistics and one-hot encoders are fit only on training folds, so
  there is no data leakage.
- Re-running `python titanic_model.py` regenerates `predictions.csv`
  deterministically.

## Output format

`predictions.csv` has exactly two columns, 418 rows (one per test passenger),
no missing values, and integer `Survived` values in `{0, 1}`:

```
PassengerId,Survived
892,0
893,1
894,0
895,0
896,1
...
```
