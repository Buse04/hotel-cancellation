"""Rebuild Buse's four tuned models and analyse them: permutation importance and leakage ablation.

The best hyperparameters of every model and experiment were saved by the CV
notebooks in results/cv_summary_<model>.csv. This module reads them, rebuilds the
same pipelines, and refits them once, so the analysis does not have to repeat the
grid searches.

Models: Logistic Regression, XGBoost, MLP, Embedding MLP.
Experiments: random, size_matched, temporal (see cv_tuning.experiment_sets).
"""

import re
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .cv_tuning import experiment_sets
from .data_split import split_features_target
from .evaluation import RESULTS_DIR

MODELS = ["Logistic Regression", "XGBoost", "MLP", "Embedding MLP"]
SUMMARY_FILES = {
    "Logistic Regression": "cv_summary_logreg.csv",
    "XGBoost": "cv_summary_xgboost.csv",
    "MLP": "cv_summary_mlp.csv",
    "Embedding MLP": "cv_summary_embedding_mlp.csv",
}

# Features that may be filled in at check-in or after the booking was made,
# so for a canceled booking they can partly reveal the outcome.
ARRIVAL_TIME_FEATURES = ["required_car_parking_spaces", "assigned_room_type", "booking_changes"]
ABLATIONS = {
    "all features": [],
    "without arrival-time features": ARRIVAL_TIME_FEATURES,
    "without arrival-time features and country": ARRIVAL_TIME_FEATURES + ["country"],
}


# ------------------------------------------------------------------ pipelines

def _column_types(X):
    numerical = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numerical]
    return numerical, categorical


def _one_hot():
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)


def build_pipeline(model_name, X):
    """The same (untuned) pipeline as in the model's notebook, for the columns of X."""
    numerical, categorical = _column_types(X)
    scaled = ColumnTransformer([("num", StandardScaler(), numerical),
                                ("cat", _one_hot(), categorical)])
    if model_name == "Logistic Regression":
        return Pipeline([("preprocess", scaled),
                         ("model", LogisticRegression(max_iter=2000))])
    if model_name == "MLP":
        return Pipeline([("preprocess", scaled),
                         ("model", MLPClassifier(early_stopping=True, max_iter=200,
                                                 random_state=42))])
    if model_name == "XGBoost":
        from xgboost import XGBClassifier
        passthrough = ColumnTransformer([("num", "passthrough", numerical),
                                         ("cat", _one_hot(), categorical)])
        return Pipeline([("preprocess", passthrough),
                         ("model", XGBClassifier(n_estimators=500, random_state=42,
                                                 eval_metric="logloss"))])
    if model_name == "Embedding MLP":
        from .embedding_mlp import EmbeddingMLPClassifier
        return Pipeline([("model", EmbeddingMLPClassifier())])
    raise ValueError(f"Unknown model: {model_name}")


# ------------------------------------------------------------------ best settings

def _parse_value(text):
    text = text.strip()
    if text.startswith("("):
        return tuple(int(v) for v in re.findall(r"\d+", text))
    if text in ("None", "balanced"):
        return None if text == "None" else text
    number = float(text)
    return int(number) if number.is_integer() and "." not in text and "e" not in text else number


def parse_params(text):
    """'alpha=0.001, hidden_layer_sizes=(128, 64)' -> {'alpha': 0.001, 'hidden_layer_sizes': (128, 64)}"""
    return {name: _parse_value(value)
            for name, value in re.findall(r"(\w+)=(\([^)]*\)|[^,]+)", text)}


def best_params(model_name, experiment):
    summary = pd.read_csv(RESULTS_DIR / SUMMARY_FILES[model_name])
    row = summary.loc[summary["experiment"] == experiment].iloc[0]
    return parse_params(row["best_params"])


def fit_best(model_name, train, experiment, drop_columns=()):
    """Refit a model with its best CV settings for one experiment, optionally without some columns."""
    X, y = split_features_target(train)
    X = X.drop(columns=list(drop_columns))
    params = best_params(model_name, experiment)
    if model_name == "XGBoost" and "scale_pos_weight" in params and params["scale_pos_weight"] != 1:
        params["scale_pos_weight"] = (y == 0).sum() / (y == 1).sum()
    pipeline = build_pipeline(model_name, X)
    pipeline.set_params(**{f"model__{k}": v for k, v in params.items()})
    return pipeline.fit(X, y)


def _test_scores(pipeline, X_test, y_test):
    prob = pipeline.predict_proba(X_test)[:, 1]
    return {"roc_auc": roc_auc_score(y_test, prob), "f1": f1_score(y_test, prob >= 0.5)}


# ------------------------------------------------------------------ permutation importance

def run_permutation_importance(splits, models=MODELS, experiment="random", n_repeats=5,
                               results_file="permutation_importance_buse.csv"):
    """Drop in test ROC-AUC when one original feature's values are shuffled.

    Works the same way for every model (it only needs predictions), so the four
    rankings can be compared directly. A one-hot encoded feature such as country
    is shuffled as a whole. Returns a long table: model, feature, importance, std.
    """
    sets = {name: (train, test) for name, train, test in experiment_sets(splits)}
    train, test = sets[experiment]
    X_test, y_test = split_features_target(test)

    rows = []
    for model_name in models:
        start = time.time()
        pipeline = fit_best(model_name, train, experiment)
        result = permutation_importance(pipeline, X_test, y_test, scoring="roc_auc",
                                        n_repeats=n_repeats, random_state=42, n_jobs=1)
        for feature, mean, std in zip(X_test.columns, result.importances_mean,
                                      result.importances_std):
            rows.append({"model": model_name, "feature": feature,
                         "importance": mean, "std": std})
        print(f"{model_name}: done in {time.time() - start:.0f} s")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / results_file, index=False)
    return table


# ------------------------------------------------------------------ leakage ablation

def run_ablation(splits, models=MODELS, experiments=("random", "temporal"),
                 ablations=ABLATIONS, results_file="ablation_buse.csv"):
    """Retrain every model without the suspected leaky features and compare test scores.

    Hyperparameters stay at each model's best CV setting; only the columns change.
    A large drop means the model relied on information that may not be known at
    booking time.
    """
    sets = {name: (train, test) for name, train, test in experiment_sets(splits)}
    rows = []
    for experiment in experiments:
        train, test = sets[experiment]
        X_test_full, y_test = split_features_target(test)
        for model_name in models:
            for ablation, dropped in ablations.items():
                start = time.time()
                pipeline = fit_best(model_name, train, experiment, drop_columns=dropped)
                scores = _test_scores(pipeline, X_test_full.drop(columns=dropped), y_test)
                rows.append({"experiment": experiment, "model": model_name,
                             "features": ablation, **scores})
                print(f"[{experiment}] {model_name:20s} {ablation:45s} "
                      f"ROC-AUC {scores['roc_auc']:.3f}  F1 {scores['f1']:.3f}  "
                      f"({time.time() - start:.0f} s)")

    table = pd.DataFrame(rows)
    full = (table[table["features"] == "all features"]
            .set_index(["experiment", "model"])[["roc_auc", "f1"]])
    table = table.join(full, on=["experiment", "model"], rsuffix="_all")
    table["roc_auc_change"] = table["roc_auc"] - table["roc_auc_all"]
    table["f1_change"] = table["f1"] - table["f1_all"]
    table = table.drop(columns=["roc_auc_all", "f1_all"])
    table.to_csv(RESULTS_DIR / results_file, index=False)
    return table
