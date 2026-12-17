"""CPU TabNet experiments on the project's existing booking partitions.

Random: training-only nested early stopping and CV, validation F1 threshold,
then one frozen test evaluation. Temporal: predefined settings, chronological
early stopping inside 2015-2016, refit on all 2015-2016, descriptive 2017 scores.
Export numbered run directories containing metrics, diagnostics and PNG figures.
"""

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from .data_split import split_features_target
from .evaluation import evaluate
from .preprocessing import MONTHS


@dataclass(frozen=True)
class ExperimentConfig:
    """Configure the full 54-candidate decision-step and feature-selection grid."""

    seed: int = 42
    model_count: int = 1
    cv_folds: int = 5
    max_epochs: int = 100
    patience: int = 15
    batch_size: int = 1024
    virtual_batch_size: int = 128
    inner_validation_fraction: float = 0.15
    cpu_threads: int = 2
    thresholds: tuple = tuple(float(x) for x in np.round(np.arange(0.2, 0.801, 0.025), 3))

    def __post_init__(self):
        if not 1 <= self.model_count <= 54 or self.cv_folds < 2:
            raise ValueError("Use 1-54 configurations and at least two CV folds.")
        if min(self.max_epochs, self.patience, self.cpu_threads) < 1:
            raise ValueError("Epochs, patience and CPU threads must be positive.")
        if not 4 <= self.virtual_batch_size <= self.batch_size:
            raise ValueError("Require 4 <= virtual_batch_size <= batch_size.")
        if self.batch_size % self.virtual_batch_size:
            raise ValueError("batch_size must be a multiple of virtual_batch_size.")
        if not 0 < self.inner_validation_fraction < 0.5:
            raise ValueError("Inner validation fraction must lie between 0 and 0.5.")
        if not self.thresholds or not all(0 <= value <= 1 for value in self.thresholds):
            raise ValueError("Thresholds must be nonempty and inside [0, 1].")


def model_parameters(config):
    """Enumerate the complete grid, changing mask fastest and steps slowest."""
    candidates = []
    for decision_steps in (3, 5, 7):
        for feature_reuse in (1.1, 1.3, 1.5):
            for sparsity_penalty in (0.0001, 0.001, 0.01):
                for masking_method in ("entmax", "sparsemax"):
                    candidates.append(dict(
                        n_d=8, n_a=8, learning_rate=0.01, cat_emb_dim=2,
                        n_steps=decision_steps, gamma=feature_reuse,
                        lambda_sparse=sparsity_penalty, mask_type=masking_method,
                    ))
    return {f"tabnet_{index}": parameters
            for index, parameters in enumerate(candidates[:config.model_count], 1)}


def parameter_summary(parameters, config):
    """Describe every candidate and the shared training settings."""
    return pd.DataFrame([
        {"model": name, **values, "seed": config.seed, "max_epochs": config.max_epochs,
         "patience": config.patience, "batch_size": config.batch_size,
         "virtual_batch_size": config.virtual_batch_size, "device": "cpu",
         "optimizer": "Adam", "mask_type": values.get("mask_type", "sparsemax"), "weights": 0,
         "cv_folds": config.cv_folds, "cpu_threads": config.cpu_threads,
         "inner_validation_fraction": config.inner_validation_fraction,
         "early_stopping_metric": "ROC-AUC", "selection_metric": "average_precision"}
        for name, values in parameters.items()
    ])


def summarize_splits(splits):
    """Validate partition isolation and report sizes and cancellation rates."""
    expected = {"random": {"train", "validation", "test"}, "temporal": {"train", "test"}}
    if set(splits) != set(expected):
        raise ValueError("Both random and temporal experiments are required.")
    rows = []
    for experiment, partitions in splits.items():
        if set(partitions) != expected[experiment]:
            raise ValueError(f"Unexpected partitions for {experiment}.")
        seen = set()
        for name, bookings in partitions.items():
            if not bookings.index.is_unique or seen.intersection(bookings.index):
                raise ValueError(f"Duplicate/overlapping indices within {experiment}.")
            _check_target(bookings)
            seen.update(bookings.index)
            rows.append(dict(experiment=experiment, partition=name, rows=len(bookings),
                             canceled_rate=bookings.is_canceled.mean()))
    return pd.DataFrame(rows)


def check_environment():
    """Check actual imports and show versions without installing anything."""
    import sys
    try:
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier
        from importlib.metadata import version
    except ImportError as error:
        raise ImportError(
            "TabNet dependencies could not be imported in this Python environment. "
            "In a notebook cell run: %pip install pytorch-tabnet==4.1.0\n"
            "Then restart the kernel. PyTorch is also required if not installed."
        ) from error
    return pd.DataFrame([dict(python=sys.executable, torch=torch.__version__,
                              pytorch_tabnet=version("pytorch-tabnet"), device="cpu")])


class TabNetPreprocessor:
    """Train-fitted category codes (0=unseen) and numeric standardization.

    cat_idxs/cat_dims describe the encoded columns for TabNet embeddings.
    Original column order is retained, including numeric-looking category IDs.
    """

    def fit(self, features):
        """Learn category vocabularies and numeric scales from training only."""
        if features.columns.has_duplicates or features.isna().any().any():
            raise ValueError("Training features must have unique columns and no missing values.")
        self.columns = features.columns.tolist()
        self.numeric = features.select_dtypes(include="number").columns.tolist()
        self.categorical = [c for c in self.columns if c not in self.numeric]
        self.cat_idxs = [self.columns.index(c) for c in self.categorical]
        self.numeric_idxs = [self.columns.index(c) for c in self.numeric]
        if self.categorical:
            self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.encoder.fit(features[self.categorical].astype(str))
            self.cat_dims = [len(values) + 1 for values in self.encoder.categories_]
        else:
            self.cat_dims = []
        if self.numeric:
            self.scaler = StandardScaler().fit(features[self.numeric])
        return self

    def transform(self, features):
        """Return finite float32 inputs in the fitted training column order."""
        if features.columns.has_duplicates or set(features.columns) != set(self.columns):
            raise ValueError("Feature columns differ from the fitted training schema.")
        if features.isna().any().any():
            raise ValueError("Missing values remain after shared preprocessing.")
        result = np.empty((len(features), len(self.columns)), dtype=np.float32)
        if self.categorical:
            result[:, self.cat_idxs] = self.encoder.transform(features[self.categorical].astype(str)) + 1
        if self.numeric:
            result[:, self.numeric_idxs] = self.scaler.transform(features[self.numeric])
        if not np.isfinite(result).all():
            raise ValueError("TabNet inputs must contain only finite numbers.")
        return result


@dataclass
class FittedTabNet:
    """Keep a trained classifier together with its preprocessing and fit history."""

    preprocessor: TabNetPreprocessor
    classifier: object
    epochs: int
    fit_seconds: float
    history: pd.DataFrame

    def probabilities(self, bookings):
        """Predict cancellation probabilities using the fitted transformations."""
        features, _ = split_features_target(bookings)
        positive_index = list(self.classifier.classes_).index(1)
        return self.classifier.predict_proba(self.preprocessor.transform(features))[:, positive_index]

    def importance(self):
        """Return attention importance mapped to original feature names."""
        return pd.Series(self.classifier.feature_importances_, index=self.preprocessor.columns,
                         name="attention_importance").sort_values(ascending=False)


def _check_target(bookings):
    """Require both binary classes for meaningful training and AUC scoring."""
    if set(bookings.is_canceled.unique()) != {0, 1}:
        raise ValueError("Each training/evaluation partition must contain both classes 0 and 1.")


def _check_disjoint(first, second):
    """Reject duplicate or overlapping row identities between partitions."""
    if not first.index.is_unique or not second.index.is_unique or first.index.intersection(second.index).size:
        raise ValueError("Training and evaluation rows must have unique, disjoint indices.")


def fit_model(training, parameters, config, *, stopping=None, epochs=None):
    """Early-stop on stopping, or fit all training rows for fixed epochs.

    No outer CV, project validation or test set is passed as stopping data.
    CPU and num_workers=0 make the notebook portable across Windows/macOS/Linux.
    """
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier

    _check_target(training)
    features, target = split_features_target(training)
    transformer = TabNetPreprocessor().fit(features)
    x_train = transformer.transform(features)
    torch.set_num_threads(config.cpu_threads)
    options = parameters.copy()
    learning_rate = options.pop("learning_rate")
    masking_method = options.pop("mask_type", "sparsemax")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Device used : cpu")
        classifier = TabNetClassifier(
            **options, cat_idxs=transformer.cat_idxs, cat_dims=transformer.cat_dims,
            seed=config.seed, device_name="cpu", verbose=0,
            optimizer_fn=torch.optim.Adam, optimizer_params={"lr": learning_rate},
            mask_type=masking_method,
        )
    fit_options = dict(max_epochs=int(epochs if epochs is not None else config.max_epochs),
                       patience=0, batch_size=config.batch_size,
                       virtual_batch_size=config.virtual_batch_size,
                       num_workers=0, weights=0,
                       # Avoid a final singleton batch, which BatchNorm cannot train on.
                       drop_last=(len(training) > config.batch_size and
                                  len(training) % config.batch_size == 1))
    if stopping is not None:
        _check_disjoint(training, stopping)
        _check_target(stopping)
        stop_features, stop_target = split_features_target(stopping)
        fit_options.update(eval_set=[(transformer.transform(stop_features), stop_target.to_numpy(dtype=np.int64))],
                           eval_name=["stopping"], eval_metric=["logloss", "auc"],
                           patience=config.patience)
    started = perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No early stopping will be performed.*")
        classifier.fit(x_train, target.to_numpy(dtype=np.int64), **fit_options)
    elapsed = perf_counter() - started
    # The final metric (AUC) controls early stopping; epoch indices are zero-based.
    best_epochs = int(classifier.best_epoch + 1) if stopping is not None else fit_options["max_epochs"]
    history = pd.DataFrame(classifier.history.history)
    history.index = pd.RangeIndex(1, len(history) + 1, name="epoch")
    return FittedTabNet(transformer, classifier, best_epochs, elapsed, history)


def score_partition(fitted, bookings, *, name, parameters, experiment, partition,
                    threshold, training_rows):
    """Use shared evaluation and append TabNet fit and confusion diagnostics."""
    _check_target(bookings)
    probabilities = fitted.probabilities(bookings)
    target = bookings.is_canceled
    predictions = (probabilities >= threshold).astype(int)
    shared = evaluate(name, target, probabilities, results_file=None,
                      split=f"{experiment}_{partition}", threshold=threshold)
    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()
    return {**shared, "experiment": experiment, "partition": partition, **parameters,
            "threshold": threshold, "epochs": fitted.epochs, "training_rows": training_rows,
            "evaluated_rows": len(bookings), "fit_seconds": fitted.fit_seconds,
            "pr_auc": average_precision_score(target, probabilities),
            "accuracy": accuracy_score(target, predictions),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def select_f1_threshold(target, probabilities, thresholds):
    """Maximize validation F1; ties prefer the threshold nearest to 0.5."""
    trials = pd.DataFrame([
        dict(threshold=t, f1=f1_score(target, probabilities >= t, zero_division=0), distance=abs(t - 0.5))
        for t in thresholds
    ]).sort_values(["f1", "distance", "threshold"], ascending=[False, True, True]).reset_index(drop=True)
    return float(trials.iloc[0].threshold), trials.drop(columns="distance")


@dataclass
class RandomExperimentResult:
    """Store training selection, threshold tuning and the frozen test state."""

    selected_model_name: str
    selected_parameters: dict
    selected_model: FittedTabNet
    selected_threshold: float
    cv_comparison: pd.DataFrame
    cv_details: pd.DataFrame
    threshold_trials: pd.DataFrame
    evaluation_rows: list
    stopping_histories: dict
    used_indices: set
    test_evaluated: bool = field(default=False, init=False)


@dataclass
class RandomCVResult:
    """Keep training-only scores and histories for later frozen-model fitting."""

    cv_comparison: pd.DataFrame
    cv_details: pd.DataFrame
    stopping_histories: dict
    training_indices: set
    parameters: dict
    config: ExperimentConfig


def load_random_cv_checkpoint(run_directory, parameters, config, *, experiment="random"):
    """Read completed CV folds after checking the saved search configuration."""
    saved_parameters = pd.read_csv(run_directory / "hyperparameters.csv")
    try:
        pd.testing.assert_frame_equal(saved_parameters, parameter_summary(parameters, config),
                                      check_dtype=False, rtol=1e-12, atol=1e-15)
    except AssertionError as error:
        raise ValueError("Saved hyperparameters do not match the current search.") from error

    scores = pd.read_csv(run_directory / "cv_fold_scores.csv")
    score_columns = ["model", "fold", "best_epoch", "pr_auc", "roc_auc", "fit_seconds"]
    if list(scores.columns) != score_columns or scores.isna().any().any():
        raise ValueError("Invalid CV checkpoint columns or missing values.")
    if (scores.duplicated(["model", "fold"]).any()
            or not scores.model.isin(parameters).all()
            or not scores.fold.isin(range(1, config.cv_folds + 1)).all()
            or not scores.best_epoch.isin(range(1, config.max_epochs + 1)).all()
            or not scores.pr_auc.between(0, 1).all()
            or not scores.roc_auc.between(0, 1).all()
            or not np.isfinite(scores.fit_seconds).all()
            or not scores.fit_seconds.ge(0).all()):
        raise ValueError("Invalid or duplicate CV checkpoint rows.")
    completed_folds = {(row["model"], row["fold"]): row for row in scores.to_dict("records")}
    histories = {}
    history_path = run_directory / f"{experiment}_learning_history.csv"
    if history_path.is_file():
        history_table = pd.read_csv(history_path)
        completed_labels = {f"{model} / fold {fold}" for model, fold in completed_folds}
        for label, history in history_table.groupby("model_fold", sort=False):
            if label in completed_labels:
                histories[label] = history.drop(columns="model_fold").set_index("epoch")
    return completed_folds, histories


def compare_random_candidates(training, parameters, config, *, on_fold_completed=None,
                              on_candidate_completed=None, resume_from=None):
    """Compare candidates using train only; never access validation or test rows.

    Inner stopping splits estimate epochs; fresh fits score untouched outer folds.
    Optional callbacks checkpoint fold scores, completed candidates and histories.
    """
    _check_target(training)
    if not training.index.is_unique:
        raise ValueError("Training rows must have unique indices.")
    if training.is_canceled.value_counts().min() < config.cv_folds:
        raise ValueError("Insufficient observations per class for the requested CV folds.")
    cv = StratifiedKFold(config.cv_folds, shuffle=True, random_state=config.seed)
    partitions = []
    for fold, (fit_indices, score_indices) in enumerate(cv.split(training, training.is_canceled), 1):
        outer_train, outer_score = training.iloc[fit_indices], training.iloc[score_indices]
        inner_train, inner_stop = train_test_split(
            outer_train, test_size=config.inner_validation_fraction,
            stratify=outer_train.is_canceled, random_state=config.seed + fold)
        partitions.append((outer_train, outer_score, inner_train, inner_stop))
    return _compare_candidates(training, parameters, config, partitions, experiment="random",
                               on_fold_completed=on_fold_completed,
                               on_candidate_completed=on_candidate_completed, resume_from=resume_from)


def compare_temporal_candidates(training, parameters, config, **checkpoint_options):
    """Rank candidates on expanding training windows and later scoring months."""
    if not training.index.is_unique:
        raise ValueError("Training rows must have unique indices.")
    periods = _temporal_months(training)
    months = np.sort(periods.unique())
    partitions = []
    for fit_indices, score_indices in TimeSeriesSplit(n_splits=config.cv_folds).split(months):
        outer_train = training.loc[periods.isin(months[fit_indices])]
        outer_score = training.loc[periods.isin(months[score_indices])]
        _check_target(outer_score)
        inner_train, inner_stop, _ = temporal_stopping_split(outer_train, config.inner_validation_fraction)
        partitions.append((outer_train, outer_score, inner_train, inner_stop))
    return _compare_candidates(training, parameters, config, partitions,
                               experiment="temporal", **checkpoint_options)


def _compare_candidates(training, parameters, config, partitions, *, experiment,
                        on_fold_completed=None, on_candidate_completed=None, resume_from=None):
    completed_folds, histories = ({}, {}) if resume_from is None else load_random_cv_checkpoint(
        resume_from, parameters, config, experiment=experiment)
    details, summaries = [], []
    if completed_folds:
        total_folds = len(parameters) * config.cv_folds
        print(f"Resuming with {len(completed_folds)}/{total_folds} saved CV folds.", flush=True)
    for name, values in parameters.items():
        candidate_details = []
        for fold, (outer_train, outer_score, inner_train, inner_stop) in enumerate(partitions, 1):
            if (name, fold) in completed_folds:
                candidate_details.append(completed_folds[name, fold])
                continue
            stopped = fit_model(inner_train, values, config, stopping=inner_stop)
            histories[f"{name} / fold {fold}"] = stopped.history
            refitted = fit_model(outer_train, values, config, epochs=stopped.epochs)
            probabilities = refitted.probabilities(outer_score)
            row = dict(model=name, fold=fold, best_epoch=stopped.epochs,
                       pr_auc=average_precision_score(outer_score.is_canceled, probabilities),
                       roc_auc=roc_auc_score(outer_score.is_canceled, probabilities),
                       fit_seconds=stopped.fit_seconds + refitted.fit_seconds)
            candidate_details.append(row)
            if on_fold_completed is not None:
                checkpoint_rows = [*completed_folds.values(), *(
                    score for score in details + candidate_details
                    if (score["model"], score["fold"]) not in completed_folds
                )]
                on_fold_completed(pd.DataFrame(checkpoint_rows))
            print(f"{name} fold {fold}/{config.cv_folds}: AP={row['pr_auc']:.4f}, epochs={stopped.epochs}", flush=True)
            del stopped, refitted
        details.extend(candidate_details)
        scores = pd.DataFrame(candidate_details)
        summaries.append(dict(model=name, **values, cv_pr_auc_mean=scores.pr_auc.mean(),
                              cv_pr_auc_std=scores.pr_auc.std(ddof=1), cv_roc_auc_mean=scores.roc_auc.mean(),
                              final_epochs=max(1, int(np.median(scores.best_epoch))),
                              cv_fit_seconds=scores.fit_seconds.sum()))
        if on_candidate_completed is not None and any(
                (name, fold) not in completed_folds for fold in range(1, config.cv_folds + 1)):
            on_candidate_completed(pd.DataFrame(summaries), histories)
    # Exact ties prefer smaller capacity, fewer steps, then the stable model name.
    comparison = pd.DataFrame(summaries).sort_values(
        ["cv_pr_auc_mean", "n_d", "n_steps", "model"], ascending=[False, True, True, True]).reset_index(drop=True)
    comparison["selected_by_cv"] = comparison.model.eq(comparison.iloc[0].model)
    return RandomCVResult(comparison, pd.DataFrame(details), histories,
                          set(training.index), {name: values.copy() for name, values in parameters.items()}, config)


def fit_random_experiment(training, validation, parameters, config, *, cv_result=None):
    """Fit only the CV winner on all train rows and tune its validation threshold.

    Reuse training-only CV results when supplied, or compute them first. Never
    change candidates after looking at validation or test scores.
    """
    _check_disjoint(training, validation)
    _check_target(training)
    _check_target(validation)
    if cv_result is None:
        cv_result = compare_random_candidates(training, parameters, config)
    if (cv_result.training_indices != set(training.index) or
            cv_result.parameters != parameters or cv_result.config != config):
        raise ValueError("CV results must match the training rows, candidates and configuration.")
    comparison = cv_result.cv_comparison.copy()
    details = cv_result.cv_details
    histories = cv_result.stopping_histories
    selected_name = str(comparison.iloc[0].model)
    comparison["selected_by_cv"] = comparison.model == selected_name
    selected_parameters = parameters[selected_name].copy()
    epochs = int(comparison.iloc[0].final_epochs)
    selected = fit_model(training, selected_parameters, config, epochs=epochs)
    rows = [score_partition(selected, bookings, name=selected_name,
                            parameters=selected_parameters, experiment="random",
                            partition=partition, threshold=0.5, training_rows=len(training))
            for partition, bookings in [("selection_train", training), ("validation", validation)]]
    threshold, trials = select_f1_threshold(validation.is_canceled,
                                            selected.probabilities(validation), config.thresholds)
    selected_parameters = parameters[selected_name].copy()
    rows.append(score_partition(selected, validation, name=selected_name, parameters=selected_parameters,
                                experiment="random", partition="validation_selected", threshold=threshold,
                                training_rows=len(training)))
    return RandomExperimentResult(selected_name, selected_parameters, selected, threshold, comparison,
                                  pd.DataFrame(details), trials, rows, histories,
                                  set(training.index).union(validation.index))


def evaluate_random_test(selection, test, training_rows):
    """Evaluate the frozen model once, at the selected threshold; no refit."""
    if selection.test_evaluated:
        raise RuntimeError("Random test was already evaluated for this selection.")
    if not test.index.is_unique or selection.used_indices.intersection(test.index):
        raise ValueError("Random test must be disjoint from train and validation.")
    row = score_partition(selection.selected_model, test, name=selection.selected_model_name,
                          parameters=selection.selected_parameters, experiment="random", partition="test",
                          threshold=selection.selected_threshold, training_rows=training_rows)
    selection.test_evaluated = True
    return [row]


def _temporal_months(training):
    if not training.arrival_date_year.isin([2015, 2016]).all():
        raise ValueError("Temporal training must contain only 2015-2016 bookings.")
    months = training.arrival_date_month.map(MONTHS)
    if months.isna().any():
        raise ValueError("Unknown arrival month.")
    return training.arrival_date_year.astype(int) * 100 + months.astype(int)


def temporal_stopping_split(training, fraction=0.15):
    """Hold out the latest complete arrival months within 2015-2016.

    The shared preprocessing drops arrival day, so month is the finest retained
    chronological boundary. The number of months is rounded up, not row-stratified.
    """
    period = _temporal_months(training)
    periods = np.sort(period.unique())
    count = max(1, int(np.ceil(len(periods) * fraction)))
    if count >= len(periods):
        raise ValueError("Not enough arrival months for chronological early stopping.")
    cutoff = int(periods[-count])
    inner_train, inner_stop = training.loc[period < cutoff], training.loc[period >= cutoff]
    _check_target(inner_train)
    _check_target(inner_stop)
    summary = pd.DataFrame([
        dict(partition=label, rows=len(rows), first_month=int(period.loc[rows.index].min()),
             last_month=int(period.loc[rows.index].max()), canceled_rate=rows.is_canceled.mean())
        for label, rows in [("inner_train", inner_train), ("early_stopping", inner_stop)]
    ])
    return inner_train, inner_stop, summary


@dataclass
class TemporalExperimentResult:
    """Collect predefined temporal scores and training-only diagnostics."""

    evaluation_rows: list
    feature_importance: pd.DataFrame
    stopping_histories: dict
    stopping_summary: pd.DataFrame


def run_temporal_experiment(training, test, parameters, config):
    """Refit each predefined setting on all 2015-2016; 2017 cannot select it."""
    _check_disjoint(training, test)
    if not test.arrival_date_year.eq(2017).all():
        raise ValueError("Temporal test must contain only 2017 bookings.")
    inner_train, inner_stop, summary = temporal_stopping_split(training, config.inner_validation_fraction)
    rows, importances, histories = [], {}, {}
    for name, values in parameters.items():
        stopped = fit_model(inner_train, values, config, stopping=inner_stop)
        histories[name] = stopped.history
        fitted = fit_model(training, values, config, epochs=stopped.epochs)
        importances[name] = fitted.importance()
        print(f"{name} temporal: refit {stopped.epochs} epochs on all 2015-2016", flush=True)
        for partition, bookings in [("train", training), ("test", test)]:
            row = score_partition(fitted, bookings, name=name, parameters=values, experiment="temporal",
                                  partition=partition, threshold=0.5, training_rows=len(training))
            rows.append({**row, "epoch_selection_seconds": stopped.fit_seconds})
    return TemporalExperimentResult(rows, pd.DataFrame(importances).T.rename_axis("model"), histories, summary)


def combine_results(selection, random_test_rows, temporal, config):
    """Attach training metadata to scores while keeping CV results random-only."""
    temporal_rows = temporal.evaluation_rows if temporal is not None else []
    results = pd.DataFrame(selection.evaluation_rows + random_test_rows + temporal_rows)
    metadata = selection.cv_comparison.set_index("model")
    for column in ["cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "selected_by_cv"]:
        results[column] = results.model.map(metadata[column]).where(results.experiment.eq("random"))
    for column in ["seed", "max_epochs", "patience", "batch_size", "virtual_batch_size",
                   "cv_folds", "inner_validation_fraction", "cpu_threads"]:
        results[column] = getattr(config, column)
    results["device"] = "cpu"
    return results.sort_values(["experiment", "partition", "model"]).reset_index(drop=True)


def random_overfit_summary(results):
    """Compare train and validation F1 at the same fixed 0.5 threshold."""
    subset = results.loc[results.experiment.eq("random") & results.partition.isin(["selection_train", "validation"])]
    summary = subset.pivot(index="model", columns="partition", values="f1").rename(
        columns={"selection_train": "train_f1", "validation": "validation_f1"})
    summary["f1_gap"] = summary.train_f1 - summary.validation_f1
    return summary.reset_index().rename_axis(columns=None)


def create_run_directory(results_directory: str | Path) -> Path:
    """Reserve a numbered directory without overwriting earlier experiments."""
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    run_number = 1
    while True:
        run_directory = results_directory / f"run_{run_number:03d}"
        try:
            run_directory.mkdir()
        except FileExistsError:
            run_number += 1
            continue
        return run_directory


def _save_figure(figure, output_path: Path, show: bool) -> Path:
    """Save a PNG, optionally display it inline, and release plotting resources."""
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        from IPython.display import Image, display
        display(Image(filename=str(output_path)))
    plt.close(figure)
    return output_path


def plot_learning_curves(histories: dict, output_path: Path, *, show: bool = True) -> Path:
    """Plot inner training loss and stopping AUC without using test feedback."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model_label, history in histories.items():
        axes[0].plot(history.index, history["loss"], label=model_label)
        axes[1].plot(history.index, history["stopping_auc"], label=model_label)
    axes[0].set(title="Inner training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Inner early-stopping ROC-AUC", xlabel="Epoch", ylabel="ROC-AUC")
    axes[1].legend(fontsize=7, loc="best")
    return _save_figure(figure, output_path, show)


def plot_feature_importance(importance: pd.Series, title: str, output_path: Path,
                            *, show: bool = True) -> Path:
    """Plot the top original features; attention importance is not causality."""
    top_features = importance.sort_values(ascending=False).head(15).sort_values()
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(top_features.index, top_features.values, color="#16867d")
    axis.set(title=title, xlabel="Attention importance (not a causal effect)")
    return _save_figure(figure, output_path, show)


def export_metric_plots(results: pd.DataFrame, run_directory: Path,
                        *, show: bool = True) -> list[Path]:
    """Save partition-specific metrics and confusion matrices for frozen tests."""
    output_paths = []
    metric_columns = ["f1", "pr_auc", "roc_auc", "precision", "recall", "accuracy"]
    metric_labels = ["F1", "Average precision", "ROC-AUC", "Precision", "Recall", "Accuracy"]
    partitions = [("random", "validation"), ("random", "test"), ("temporal", "test")]
    for experiment, partition in partitions:
        partition_results = results.loc[
            results.experiment.eq(experiment) & results.partition.eq(partition)
        ].set_index("model")
        if partition_results.empty:
            continue
        figure, axis = plt.subplots(figsize=(12, 5))
        partition_results[metric_columns].rename(columns=dict(zip(metric_columns, metric_labels))).plot.bar(
            ax=axis, ylim=(0, 1.08), rot=0
        )
        axis.set(title=f"TabNet | {experiment} {partition} | descriptive scores",
                 xlabel="Model", ylabel="Score")
        axis.legend(fontsize=8, ncol=3)
        output_paths.append(_save_figure(
            figure, run_directory / f"{experiment}_{partition}_metrics.png", show))

    test_results = results.loc[results.partition.eq("test")]
    figure, axes = plt.subplots(1, len(test_results), figsize=(5 * len(test_results), 4), squeeze=False)
    for axis, (_, result) in zip(axes.flat, test_results.iterrows()):
        matrix = np.array([[result.tn, result.fp], [result.fn, result.tp]], dtype=int)
        axis.imshow(matrix, cmap="Blues")
        for (row_index, column_index), count in np.ndenumerate(matrix):
            axis.text(column_index, row_index, str(count), ha="center", va="center",
                      color="white" if count > matrix.max() / 2 else "black")
        axis.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted is_canceled",
                 ylabel="True is_canceled",
                 title=f"{result.experiment}: {result.model}\nThreshold = {result.threshold:.3f}")
    output_paths.append(_save_figure(figure, run_directory / "test_confusion_matrices.png", show))
    return output_paths


def export_experiment_artifacts(results: pd.DataFrame, selection: RandomExperimentResult,
                                temporal: TemporalExperimentResult | None, parameters: dict,
                                config: ExperimentConfig, run_directory: Path,
                                *, show: bool = True) -> pd.DataFrame:
    """Save reproducible CSV tables and PNG diagnostics for one complete run.

    The legacy pr_auc column stores sklearn average precision, not trapezoidal
    integration of the precision-recall curve. Temporal scores are descriptive;
    only training CV selects a random model and validation selects its threshold.
    """
    random_importance = selection.selected_model.importance()
    importance_tables = [random_importance.rename_axis("feature").reset_index().assign(
        experiment="random", model=selection.selected_model_name)]
    temporal_importance = temporal.feature_importance if temporal is not None else pd.DataFrame()
    for model_name, feature_scores in temporal_importance.iterrows():
        importance_tables.append(feature_scores.rename("attention_importance").rename_axis(
            "feature").reset_index().assign(experiment="temporal", model=model_name))
    feature_importance = pd.concat(importance_tables, ignore_index=True)
    overfit_summary = random_overfit_summary(results)
    tables = {
        "model_results": results,
        "test_summary": results.loc[results.partition.eq("test"), [
            "experiment", "model", "threshold", "epochs", "f1", "pr_auc", "roc_auc",
            "precision", "recall", "accuracy", "fit_seconds",
        ]].reset_index(drop=True),
        "hyperparameters": parameter_summary(parameters, config),
        "cv_comparison": selection.cv_comparison,
        "cv_fold_scores": selection.cv_details,
        "threshold_trials": selection.threshold_trials,
        "overfit_summary": overfit_summary,
        "feature_importance": feature_importance,
        "selected_model": pd.DataFrame([{
            "model": selection.selected_model_name, **selection.selected_parameters,
            "threshold": selection.selected_threshold, "epochs": selection.selected_model.epochs,
            "selection_metric": "training_cv_average_precision",
        }]),
    }
    for table_name, table in tables.items():
        table.to_csv(run_directory / f"{table_name}.csv", index=False)

    history_groups = [("random", selection.stopping_histories)]
    if temporal is not None:
        history_groups.append(("temporal", temporal.stopping_histories))
    for experiment, histories in history_groups:
        history_table = pd.concat([
            history.reset_index().assign(model_fold=model_label)
            for model_label, history in histories.items()
        ], ignore_index=True)
        history_table.to_csv(run_directory / f"{experiment}_learning_history.csv", index=False)
        displayed_histories = histories
        if experiment == "random":
            top_models = set(selection.cv_comparison.head(3).model)
            displayed_histories = {label: history for label, history in histories.items()
                                   if label.split(" / fold ")[0] in top_models}
        plot_learning_curves(displayed_histories, run_directory / f"{experiment}_learning_curves.png", show=show)

    export_metric_plots(results, run_directory, show=show)
    plot_feature_importance(random_importance, "Selected random TabNet | top features",
                            run_directory / "random_feature_importance.png", show=show)
    temporal_importance = temporal.feature_importance if temporal is not None else pd.DataFrame()
    for model_name, feature_scores in temporal_importance.iterrows():
        plot_feature_importance(feature_scores, f"Temporal {model_name} | top features",
                                run_directory / f"temporal_{model_name}_feature_importance.png", show=show)

    figure, axis = plt.subplots(figsize=(8, 4))
    threshold_trials = selection.threshold_trials.sort_values("threshold")
    axis.plot(threshold_trials.threshold, threshold_trials.f1, marker="o", markersize=3)
    axis.axvline(selection.selected_threshold, color="#a53333", linestyle="--",
                 label=f"Selected threshold: {selection.selected_threshold:.3f}")
    axis.set(title="Selected random model | validation threshold search",
             xlabel="Decision threshold", ylabel="Validation F1")
    axis.legend()
    _save_figure(figure, run_directory / "validation_threshold_search.png", show)

    figure, axis = plt.subplots(figsize=(9, 4))
    overfit_summary.set_index("model")[["train_f1", "validation_f1"]].plot.bar(
        ax=axis, ylim=(0, 1), rot=0)
    axis.set(title="Random train vs validation | threshold 0.5", ylabel="F1", xlabel="Model")
    _save_figure(figure, run_directory / "random_overfit_diagnostics.png", show)

    artifacts = pd.DataFrame([
        {"file": path.name, "bytes": path.stat().st_size}
        for path in sorted(run_directory.iterdir()) if path.is_file()
    ])
    artifacts.to_csv(run_directory / "artifact_manifest.csv", index=False)
    return artifacts
