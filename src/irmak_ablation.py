"""Run with python -m src.irmak_ablation from the repository root.

Use the same training partitions and cumulative feature removals as Buse's
ablation. Freeze each split's CV selection before fitting any reduced model.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from .cv_tuning import experiment_sets
from .data_split import main as create_splits, split_features_target
from .evaluation import RESULTS_DIR
from .final_models import ABLATIONS
from .irmak_lightgbm import (
    ExperimentConfig, build_booking_encoder, build_lightgbm_pipeline,
    cancellation_probabilities, sample_model_parameters,
)


OUTPUT = RESULTS_DIR / "irmak_ablation"
MODELS = ("Random Forest", "LightGBM")


def selected_candidates():
    """Random winners from the original runs and temporal winners from shuffled CV."""
    temporal = pd.read_csv(RESULTS_DIR / "final_results" / "temporal_cv_summary.csv")
    selected = {}
    for family, path in zip(MODELS, ["irmak_randomForest/model_results_3.csv",
                                     "irmak_lightgbm/model_results_1.csv"]):
        runs = pd.read_csv(RESULTS_DIR / path)
        random_test = runs.query("experiment == 'random' and partition == 'test'")
        selected["random", family] = random_test["model"].item()
        selected["temporal", family] = temporal.loc[temporal.model == family, "candidate"].item()
    return selected


def build_model(features, family, candidate):
    config = ExperimentConfig(model_jobs=5)
    if family == "LightGBM":
        params = sample_model_parameters(config)[candidate]
        return build_lightgbm_pipeline(features, params, config)

    # Both CV runs selected forest #9 with the same settings.
    if candidate not in {"random_randomForest_9", "temporal_randomForest_9"}:
        raise ValueError(f"Check the selected forest parameters for {candidate}.")
    classifier = RandomForestClassifier(
        n_estimators=200, max_depth=20, min_samples_leaf=2, max_features=0.3,
        random_state=config.random_seed, n_jobs=config.model_jobs,
    )
    return Pipeline([("preprocessing", build_booking_encoder(features)), ("classifier", classifier)])


def run_ablation():
    selected = selected_candidates()
    rows = []
    for experiment, train, test in experiment_sets(create_splits()):
        if experiment not in ("random", "temporal"):
            continue
        X_train, y_train = split_features_target(train)
        X_test, y_test = split_features_target(test)
        for family in MODELS:
            candidate = selected[experiment, family]
            for label, dropped in ABLATIONS.items():
                print(f"{experiment} | {candidate} | {label}", flush=True)
                features = X_train.drop(columns=dropped)
                model = build_model(features, family, candidate)
                model.fit(features, y_train)
                probabilities = cancellation_probabilities(model, X_test.drop(columns=dropped))
                score = roc_auc_score(y_test, probabilities)
                print(f"Test ROC-AUC {score:.6f}", flush=True)
                rows.append(dict(
                    experiment=experiment, model=family, candidate=candidate, features=label,
                    dropped_columns=", ".join(dropped), train_rows=len(train), test_rows=len(test),
                    roc_auc=score,
                ))
    results = pd.DataFrame(rows)
    keys = ["experiment", "model"]
    baseline = results[results.features == "all features"].set_index(keys).roc_auc
    results = results.join(baseline.rename("baseline"), on=keys)
    results["roc_auc_change"] = results.roc_auc - results.baseline
    return results.drop(columns="baseline")


if __name__ == "__main__":
    results = run_ablation()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "ablation_scores.csv", index=False)
