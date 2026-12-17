"""Evaluate models with the same metrics and save the results.

Every model is scored the same way, so all results can be compared in one table.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def evaluate(
    model_name: str,
    y_true: pd.Series,
    y_prob,
    results_file: str | None,
    split: str = "random_test",
    threshold: float = 0.5,
) -> dict:
    """Compute shared metrics; append to CSV when results_file is provided."""
    y_pred = (y_prob >= threshold).astype(int)

    scores = {
        "model": model_name,
        "split": split,
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }
    print(f"{model_name} ({split}): F1={scores['f1']:.3f}, ROC-AUC={scores['roc_auc']:.3f}")
    if results_file is not None:
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / results_file
        pd.DataFrame([scores]).to_csv(
            path, mode="a", header=not path.is_file(), index=False
        )
    return scores


def plot_selected_test_models(results, data_splits, build_model, results_path,
                              model_label, *, random_pipeline=None, show=True):
    """Plot the CV-selected random model and the highest-test-F1 temporal model.

    Temporal selection is descriptive: the same 2017 test scores select and
    report the winner. ROC/PR curves require per-booking probabilities, so fit
    only the selected configurations if their fitted pipelines are unavailable.
    Existing CSV scores are checked against the reproduced predictions.
    ``build_model`` receives a selected result row and its training features.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import (
        average_precision_score, precision_recall_curve, roc_curve,
    )
    from .data_split import split_features_target

    test_rows = results.loc[results["partition"].eq("test")].copy()
    random_rows = test_rows.loc[test_rows["experiment"].eq("random")]
    temporal_rows = test_rows.loc[test_rows["experiment"].eq("temporal")]
    if len(random_rows) != 1 or temporal_rows.empty or temporal_rows["model"].duplicated().any():
        raise ValueError("Expected one selected random test row and unique temporal test rows.")
    temporal_rows = temporal_rows.sort_values(
        ["f1", "roc_auc", "model"], ascending=[False, False, True], kind="stable")
    selected = pd.concat([random_rows, temporal_rows.head(1)], ignore_index=True)
    selected["selection_basis"] = ["Training CV / 1-SE", "Highest test F1 (tie: ROC-AUC)"]
    curves = {}
    metrics = ["f1", "roc_auc", "precision", "recall"]
    for row in selected.itertuples(index=False):
        experiment = row.experiment
        features, target = split_features_target(data_splits[experiment]["test"])
        pipeline = random_pipeline if experiment == "random" else None
        if pipeline is None:
            training_features, training_target = split_features_target(data_splits[experiment]["train"])
            pipeline = build_model(selected.loc[selected["experiment"].eq(experiment)].iloc[0], training_features)
            print(f"Fitting {experiment}: {row.model} for test curves", flush=True)
            pipeline.fit(training_features, training_target)
        positive_index = list(pipeline.classes_).index(1)
        probabilities = pipeline.predict_proba(features)[:, positive_index]
        predictions = (probabilities >= row.threshold).astype(int)
        reproduced = [
            f1_score(target, predictions, zero_division=0),
            roc_auc_score(target, probabilities),
            precision_score(target, predictions, zero_division=0),
            recall_score(target, predictions, zero_division=0),
        ]
        expected = [getattr(row, metric) for metric in metrics]
        if len(target) != row.evaluated_rows or not np.allclose(reproduced, expected, atol=1e-9, rtol=0):
            raise ValueError(f"Reproduced {experiment} predictions differ from the result CSV. Rerun the experiment.")
        false_positive, true_positive, _ = roc_curve(target, probabilities)
        precision, recall, _ = precision_recall_curve(target, probabilities)
        curves[experiment] = {
            "fpr": false_positive, "tpr": true_positive,
            "precision": precision, "recall": recall,
            "ap": average_precision_score(target, probabilities),
            "prevalence": float(target.mean()),
        }

    colors = {"random": "#31577D", "temporal": "#C36B32"}
    provenance = " | ".join(
        f"{row.experiment.title()}: {row.model}, threshold {row.threshold:.2f}"
        for row in selected.itertuples(index=False))
    note = ("Temporal model selected by highest 2017 test F1 (tie: ROC-AUC); the same test set reports performance.\n"
            "Temporal results are descriptive and may be optimistic after model selection.")
    paths = []
    results_path = Path(results_path)

    def save(figure, axis, name, title):
        axis.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=18)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(alpha=0.18)
        figure.text(0.07, 0.11, provenance, fontsize=8.5, color="#465464")
        figure.text(0.07, 0.035, note, fontsize=8.5, color="#465464", linespacing=1.5)
        figure.tight_layout(rect=(0, 0.16, 1, 1))
        path = results_path.with_name(f"selected_test_{name}_{results_path.stem}.png")
        figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        paths.append(path)
        if show:
            from IPython.display import display
            display(figure)
        plt.close(figure)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        figure, axis = plt.subplots(figsize=(11, 7))
        positions = np.arange(len(metrics))
        for offset, row in zip([-0.19, 0.19], selected.itertuples(index=False)):
            bars = axis.bar(positions + offset, [getattr(row, metric) for metric in metrics],
                            width=0.36, color=colors[row.experiment], label=row.experiment.title())
            axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
        axis.set_xticks(positions, ["F1", "ROC-AUC", "Precision", "Recall"])
        axis.set(ylim=(0, 1.08), ylabel="Test score")
        axis.set_yticks(np.arange(0, 1.01, 0.2))
        axis.legend(loc="upper right", frameon=False, ncol=2)
        save(figure, axis, "metrics", f"{model_label} | Selected models: random vs temporal test")

        figure, axis = plt.subplots(figsize=(10, 7))
        for row in selected.itertuples(index=False):
            curve = curves[row.experiment]
            axis.plot(curve["fpr"], curve["tpr"], color=colors[row.experiment], linewidth=2,
                      label=f"{row.experiment.title()} (ROC-AUC = {row.roc_auc:.3f})")
        axis.plot([0, 1], [0, 1], "--", color="#8A959F", label="Chance (AUC = 0.500)")
        axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate (recall)")
        axis.legend(loc="lower right", frameon=False)
        save(figure, axis, "roc", f"{model_label} | Test ROC curves")

        figure, axis = plt.subplots(figsize=(10, 7))
        for row in selected.itertuples(index=False):
            curve = curves[row.experiment]
            color = colors[row.experiment]
            axis.step(curve["recall"], curve["precision"], where="post", color=color, linewidth=2,
                      label=f"{row.experiment.title()} (AP = {curve['ap']:.3f})")
            axis.axhline(curve["prevalence"], linestyle=":", color=color, alpha=0.8,
                         label=f"{row.experiment.title()} baseline = {curve['prevalence']:.3f}")
        axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
        axis.legend(loc="lower left", frameon=False, fontsize=9)
        save(figure, axis, "precision_recall", f"{model_label} | Test precision-recall curves")

    columns = ["experiment", "model", "selection_basis", "threshold", *metrics]
    return selected[columns], paths
