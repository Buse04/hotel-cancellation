"""Hyperparameter tuning with stratified k-fold cross-validation.

The same tuning is repeated on three train/test pairs so the results can be
compared directly:

- random:       train + validation of the 70/15/15 split -> random test (15%)
- size_matched: random stratified train with the temporal train's size -> its test
- temporal:     2015–2016 bookings -> 2017 bookings

In every case the grid search runs only on the training part; the test part is
used once, by the refitted best model. The decision threshold can also be tuned
on the training part (out-of-fold predictions) with run_threshold_experiments.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from .data_split import split_features_target
from .evaluation import evaluate

SCORING = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def model_step_name(pipeline):
    """Name of the last pipeline step (the model), e.g. 'model' or 'classifier'."""
    return pipeline.steps[-1][0]


def tune_with_cv(pipeline, param_grid, X, y, n_splits=5, refit="f1",
                 random_state=42, n_jobs=-1):
    """Grid search with stratified k-fold CV; returns the fitted GridSearchCV.

    param_grid uses plain model parameter names (e.g. {"C": [0.1, 1]}); the
    pipeline step prefix is added here. The best setting by `refit` is refitted
    on all of X, y.
    """
    step = model_step_name(pipeline)
    grid = {f"{step}__{name}": values for name, values in param_grid.items()}
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = GridSearchCV(clone(pipeline), grid, scoring=SCORING, refit=refit,
                          cv=cv, n_jobs=n_jobs)
    search.fit(X, y)
    return search


def cv_table(search):
    """Mean and std of every CV metric for every setting, best setting first."""
    results = pd.DataFrame(search.cv_results_)
    step_prefix = model_step_name(search.estimator) + "__"
    params = results["params"].apply(
        lambda p: ", ".join(f"{k.removeprefix(step_prefix)}={v}" for k, v in p.items())
    )
    table = pd.DataFrame({"params": params})
    for metric in SCORING:
        table[f"cv_{metric}"] = results[f"mean_test_{metric}"]
        table[f"cv_{metric}_std"] = results[f"std_test_{metric}"]
    table["rank"] = results[f"rank_test_{search.refit}"]
    return table.sort_values("rank").reset_index(drop=True)


def experiment_sets(splits):
    """The three (name, train, test) pairs used in every CV experiment."""
    random_train = pd.concat([splits["random"]["train"], splits["random"]["validation"]])
    return [
        ("random", random_train, splits["random"]["test"]),
        ("size_matched", splits["size_matched"]["train"], splits["size_matched"]["test"]),
        ("temporal", splits["temporal"]["train"], splits["temporal"]["test"]),
    ]


def run_cv_experiments(pipeline, make_grid, model_name, splits,
                       results_file="results_buse_cv.csv", **cv_kwargs):
    """Tune with CV on each training set, then evaluate the best model once on its test set.

    make_grid(y_train) returns the parameter grid, so settings that depend on
    the training data (like XGBoost's scale_pos_weight) are computed per set.
    Returns a summary dataframe (one row per experiment) and the fitted searches.
    """
    rows, searches = [], {}
    for name, train, test in experiment_sets(splits):
        X_train, y_train = split_features_target(train)
        X_test, y_test = split_features_target(test)

        search = tune_with_cv(pipeline, make_grid(y_train), X_train, y_train, **cv_kwargs)
        best = cv_table(search).iloc[0]
        print(f"[{name}] best: {best['params']}  "
              f"(CV F1 {best['cv_f1']:.3f} ± {best['cv_f1_std']:.3f})")

        y_prob = search.predict_proba(X_test)[:, 1]
        scores = evaluate(model_name, y_test, y_prob, results_file, split=f"{name}_test")

        rows.append({
            "experiment": name,
            "train_rows": len(train),
            "best_params": best["params"],
            "cv_f1": best["cv_f1"], "cv_f1_std": best["cv_f1_std"],
            "cv_roc_auc": best["cv_roc_auc"], "cv_roc_auc_std": best["cv_roc_auc_std"],
            "test_f1": scores["f1"], "test_roc_auc": scores["roc_auc"],
            "test_precision": scores["precision"], "test_recall": scores["recall"],
        })
        searches[name] = search
    return pd.DataFrame(rows), searches


def best_f1_threshold(estimator, X, y, n_splits=5, random_state=42):
    """Threshold that maximizes F1 on out-of-fold predictions of the training set.

    Each training row is predicted by a model that did not see it, so the
    threshold is chosen without touching the test set.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_prob = cross_val_predict(clone(estimator), X, y, cv=cv,
                                 method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, oof_prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = np.argmax(f1[:-1])
    return float(thresholds[best]), float(f1[best])


def run_threshold_experiments(searches, model_name, splits,
                              results_file="results_buse_cv.csv"):
    """For each experiment's best model: tune the threshold on the training set, test once.

    Uses the fitted searches returned by run_cv_experiments. Results are saved
    under the model name with " (tuned threshold)" appended.
    """
    rows = []
    for name, train, test in experiment_sets(splits):
        X_train, y_train = split_features_target(train)
        X_test, y_test = split_features_target(test)
        search = searches[name]

        threshold, oof_f1 = best_f1_threshold(search.best_estimator_, X_train, y_train)
        print(f"[{name}] threshold {threshold:.3f} (out-of-fold F1 {oof_f1:.3f})")

        y_prob = search.predict_proba(X_test)[:, 1]
        scores = evaluate(f"{model_name} (tuned threshold)", y_test, y_prob, results_file,
                          split=f"{name}_test", threshold=threshold)
        rows.append({"experiment": name, "threshold": threshold, "oof_f1": oof_f1,
                     "test_f1": scores["f1"], "test_roc_auc": scores["roc_auc"],
                     "test_precision": scores["precision"], "test_recall": scores["recall"]})
    return pd.DataFrame(rows)
