"""
Titanic survival prediction - reproducible end-to-end script.

Run with:
    python titanic_model.py

Inputs (must be in the same folder):
    train.csv
    test.csv

Output:
    predictions.csv  (PassengerId, Survived)
"""

import random
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
OUTPUT_PATH = "predictions.csv"

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ---------------------------------------------------------------------------
# Feature engineering (stateless)
# ---------------------------------------------------------------------------
def extract_title(name: str) -> str:
    """Map a raw passenger name to one of: Mr, Mrs, Miss, Master, Rare."""
    match = re.search(r",\s*([^\.]+)\.", name)
    if not match:
        return "Rare"
    title = match.group(1).strip().lower()

    if title == "mr":
        return "Mr"
    if title in {"mrs", "mme", "countess", "lady", "dona"}:
        return "Mrs"
    if title in {"miss", "mlle", "ms"}:
        return "Miss"
    if title == "master":
        return "Master"
    return "Rare"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all deterministic feature engineering. No fitting happens here."""
    df = df.copy()

    df["Title"] = df["Name"].apply(extract_title)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    return df


# ---------------------------------------------------------------------------
# Leak-free imputation transformer
# ---------------------------------------------------------------------------
class TitanicImputer(BaseEstimator, TransformerMixin):
    """Impute missing values using statistics learned only from the fit data.

    - Age: median grouped by (Pclass, Sex), global median fallback
    - Embarked: mode
    - Fare: median grouped by Pclass, global median fallback
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()
        self.age_by_ = X.groupby(["Pclass", "Sex"])["Age"].median()
        self.age_global_ = X["Age"].median()
        self.embarked_mode_ = X["Embarked"].mode(dropna=True)[0]
        self.fare_by_ = X.groupby("Pclass")["Fare"].median()
        self.fare_global_ = X["Fare"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Age via (Pclass, Sex) group median
        idx = pd.MultiIndex.from_frame(X[["Pclass", "Sex"]])
        age_map = self.age_by_.reindex(idx).to_numpy()
        X["Age"] = X["Age"].fillna(pd.Series(age_map, index=X.index))
        X["Age"] = X["Age"].fillna(self.age_global_)

        # Embarked via mode
        X["Embarked"] = X["Embarked"].fillna(self.embarked_mode_)

        # Fare via Pclass median
        fare_map = X["Pclass"].map(self.fare_by_)
        X["Fare"] = X["Fare"].fillna(fare_map).fillna(self.fare_global_)

        return X


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "HasCabin",
]
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title"]

# Columns kept out of the model features
DROP_COLUMNS = ["PassengerId", "Name", "Ticket", "Cabin", "Survived"]


def build_pipeline(classifier) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("imputer", TitanicImputer()),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns the pipeline needs (engineered + raw helpers)."""
    return df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def make_model_factories() -> dict:
    return {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": lambda: GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }


# Small, model-specific tuning grids
PARAM_GRIDS = {
    "Logistic Regression": {"classifier__C": [0.1, 1.0, 10.0]},
    "Random Forest": {
        "classifier__n_estimators": [200, 400],
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_leaf": [1, 3],
    },
    "Gradient Boosting": {
        "classifier__n_estimators": [100, 200],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 4],
    },
}


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def main() -> None:
    # ---- Step 1: inspect / load -------------------------------------------
    print("=" * 70)
    print("STEP 1: Load and inspect data")
    print("=" * 70)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    print(f"train.csv shape: {train.shape}")
    print(f"test.csv  shape: {test.shape}")
    print(f"\nTrain columns: {list(train.columns)}")
    print(f"Test  columns: {list(test.columns)}")
    print("\nTrain dtypes:")
    print(train.dtypes.to_string())
    print("\nTrain missing values:")
    print(train.isna().sum().to_string())
    print("\nTest missing values:")
    print(test.isna().sum().to_string())

    # Keep PassengerId aside for the submission
    train_ids = train["PassengerId"].copy()
    test_ids = test["PassengerId"].copy()
    y = train["Survived"].copy()

    # ---- Step 2: feature engineering --------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: Feature engineering")
    print("=" * 70)
    train_fe = engineer_features(train)
    test_fe = engineer_features(test)
    X = model_features(train_fe)
    X_test = model_features(test_fe)

    print(f"Engineered features: {list(X.columns)}")
    print(f"Title counts (train):\n{train_fe['Title'].value_counts().to_string()}")
    print(
        "HasCabin rate (train/test): "
        f"{train_fe['HasCabin'].mean():.3f} / {test_fe['HasCabin'].mean():.3f}"
    )

    # ---- Step 3: train/validation split -----------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: Modeling")
    print("=" * 70)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Training rows: {len(X_tr)} | Validation rows: {len(X_val)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, factory in make_model_factories().items():
        pipe = build_pipeline(factory())
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_val)
        metrics = evaluate(y_val, y_pred)
        cv_scores = cross_val_score(
            build_pipeline(factory()), X, y, cv=cv, scoring="accuracy", n_jobs=-1
        )
        metrics["cv_accuracy_mean"] = cv_scores.mean()
        metrics["cv_accuracy_std"] = cv_scores.std()
        results[name] = metrics

        print(f"\n{name}")
        print(
            f"  Validation  -> accuracy: {metrics['accuracy']:.4f} | "
            f"precision: {metrics['precision']:.4f} | "
            f"recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}"
        )
        print(
            f"  5-fold CV accuracy: {metrics['cv_accuracy_mean']:.4f} "
            f"(+/- {metrics['cv_accuracy_std']:.4f})"
        )

    # Pick best model by validation F1 (tie-break: accuracy, then CV)
    best_name = max(
        results,
        key=lambda k: (results[k]["f1"], results[k]["accuracy"], results[k]["cv_accuracy_mean"]),
    )
    best_metrics = results[best_name]
    print(f"\nBest baseline model: {best_name} (validation F1 = {best_metrics['f1']:.4f})")

    # ---- Optional tuning with GridSearchCV --------------------------------
    print("\n" + "=" * 70)
    print(f"STEP 3b: Tuning {best_name} with a small GridSearchCV")
    print("=" * 70)
    tuned_pipe = build_pipeline(make_model_factories()[best_name]())
    grid = GridSearchCV(
        tuned_pipe,
        param_grid=PARAM_GRIDS[best_name],
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_tr, y_tr)  # tune only on the 80% training split
    print(f"Best params: {grid.best_params_}")
    print(f"Best CV F1 (training split): {grid.best_score_:.4f}")

    tuned_val_pred = grid.predict(X_val)
    tuned_metrics = evaluate(y_val, tuned_val_pred)
    print(
        f"Tuned validation -> accuracy: {tuned_metrics['accuracy']:.4f} | "
        f"precision: {tuned_metrics['precision']:.4f} | "
        f"recall: {tuned_metrics['recall']:.4f} | F1: {tuned_metrics['f1']:.4f}"
    )

    # Retrain the tuned model on the FULL training set
    final_model = build_pipeline(make_model_factories()[best_name]())
    final_model.set_params(**grid.best_params_)
    final_model.fit(X, y)
    print(f"Retrained {best_name} on the full training set ({len(X)} rows).")

    # ---- Step 4: prediction ----------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4: Predict on test.csv and save submission")
    print("=" * 70)
    test_pred = final_model.predict(X_test).astype(int)

    submission = pd.DataFrame(
        {"PassengerId": test_ids.to_numpy(), "Survived": test_pred}
    )
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH}")

    # ---- Step 5: verification --------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 5: Verify predictions.csv")
    print("=" * 70)
    sub = pd.read_csv(OUTPUT_PATH)

    expected_cols = ["PassengerId", "Survived"]
    assert list(sub.columns) == expected_cols, f"Bad columns: {list(sub.columns)}"
    assert len(sub) == len(test), f"Bad row count: {len(sub)} vs {len(test)}"
    assert sub.isna().sum().sum() == 0, "Missing values found"
    assert set(sub["Survived"].unique()).issubset({0, 1}), "Non-binary predictions"
    assert sub["PassengerId"].is_unique, "Duplicate PassengerId values"
    assert (sub["PassengerId"].to_numpy() == test_ids.to_numpy()).all(), "PassengerId mismatch"

    print(f"Columns     : {list(sub.columns)}")
    print(f"Rows        : {len(sub)}")
    print(f"Missing     : {int(sub.isna().sum().sum())}")
    print(f"Survived 0/1: {sub['Survived'].value_counts().sort_index().to_dict()}")
    print("\nFirst 5 rows:")
    print(sub.head().to_string(index=False))

    # ---- Summary ----------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    flagged_by_grid = best_name
    print(f"Best model          : {flagged_by_grid} (GridSearchCV-tuned)")
    print(f"Best params         : {grid.best_params_}")
    print(
        f"Baseline validation : accuracy {best_metrics['accuracy']:.4f} | "
        f"precision {best_metrics['precision']:.4f} | "
        f"recall {best_metrics['recall']:.4f} | F1 {best_metrics['f1']:.4f}"
    )
    print(
        f"Tuned validation    : accuracy {tuned_metrics['accuracy']:.4f} | "
        f"precision {tuned_metrics['precision']:.4f} | "
        f"recall {tuned_metrics['recall']:.4f} | F1 {tuned_metrics['f1']:.4f}"
    )
    print(f"5-fold CV accuracy  : {best_metrics['cv_accuracy_mean']:.4f} "
          f"(+/- {best_metrics['cv_accuracy_std']:.4f})")
    print(f"Predictions written : {OUTPUT_PATH} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
