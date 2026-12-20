"""Run with python -m scripts.run_irmak_temporal_cv from the repository root."""

import json

import pandas as pd
from joblib import parallel_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterSampler, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_split import split_features_target, temporal_split
from src.evaluation import RESULTS_DIR
from src.irmak_lightgbm import (
    ExperimentConfig, build_booking_encoder, build_lightgbm_pipeline,
    cancellation_probabilities, sample_model_parameters,
)
from src.preprocessing import main as preprocess_bookings


def forest_parameters(config):
    """Reproduce the ordered candidate list in irmak_randomForest.ipynb."""
    space = {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_leaf": [2, 5, 10, 20],
        "max_features": ["sqrt", 0.3, 0.5],
        "class_weight": [None, "balanced"],
    }
    samples = ParameterSampler(space, n_iter=config.model_count, random_state=config.random_seed)
    return {f"temporal_randomForest_{i}": params for i, params in enumerate(samples, 1)}


def main():
    config = ExperimentConfig(model_jobs=1)
    train, test = temporal_split(preprocess_bookings())
    X, y = split_features_target(train)
    X_test, y_test = split_features_target(test)
    cv = StratifiedKFold(config.cv_folds, shuffle=True, random_state=config.random_seed)
    folds = list(cv.split(X, y))
    forest = Pipeline([
        ("preprocessing", build_booking_encoder(X)),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=config.random_seed,
                                              n_jobs=config.model_jobs)),
    ])
    experiments = [
        ("Random Forest", forest, forest_parameters(config)),
        ("LightGBM", build_lightgbm_pipeline(X, {}, config), sample_model_parameters(config)),
    ]
    summaries = []
    details = []
    for family, pipeline, candidates in experiments:
        # Each dictionary represents one fixed candidate, preserving notebook IDs.
        grid = [
            {f"classifier__{key}": [value] for key, value in params.items()}
            for params in candidates.values()
        ]
        search = GridSearchCV(
            pipeline, grid, cv=folds, scoring={"ap": "average_precision", "roc_auc": "roc_auc"},
            refit="ap", n_jobs=config.cv_folds, error_score="raise", verbose=2,
        )
        print(f"{family}: {len(X)} training rows, {len(X_test)} test rows", flush=True)
        with parallel_config(backend="threading"):
            search.fit(X, y)
        scores = search.cv_results_
        best = search.best_index_
        for i, (name, params) in enumerate(candidates.items()):
            for fold in range(len(folds)):
                details.append(dict(
                    model=family, candidate=name, parameters=json.dumps(params, sort_keys=True),
                    selected=i == best, fold=fold + 1, ap=scores[f"split{fold}_test_ap"][i],
                    roc_auc=scores[f"split{fold}_test_roc_auc"][i],
                ))
        probabilities = cancellation_probabilities(search.best_estimator_, X_test)
        test_auc = roc_auc_score(y_test, probabilities)
        cv_auc = scores["mean_test_roc_auc"][best]
        summaries.append(dict(
            model=family, candidate=list(candidates)[best], train_rows=len(X), test_rows=len(X_test),
            cv_ap=scores["mean_test_ap"][best], cv_roc_auc=cv_auc,
            test_roc_auc=test_auc, gap=test_auc - cv_auc,
        ))
        print(summaries[-1], flush=True)

    output = RESULTS_DIR / "final_results"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(details).to_csv(output / "temporal_cv_folds.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "temporal_cv_summary.csv", index=False)


if __name__ == "__main__":
    main()
