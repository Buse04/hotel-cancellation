"""Run the 54-candidate temporal TabNet search and score the frozen 2017 test."""

import argparse
from pathlib import Path

import pandas as pd

from src.data_split import temporal_split
from src.preprocessing import main as preprocess_bookings
from src.irmak_tabnet import (
    ExperimentConfig, compare_temporal_candidates, create_run_directory,
    export_metric_plots, fit_model, model_parameters, parameter_summary,
    plot_feature_importance, score_partition,
)


def write_table(table, output_path):
    """Replace a CSV after the new version has been fully written."""
    temporary_path = output_path.with_suffix(".tmp")
    table.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-run", type=Path, help="Continue a saved temporal run.")
    args = parser.parse_args()
    config = ExperimentConfig(model_count=54, cv_folds=3)
    candidates = model_parameters(config)
    results_root = Path(__file__).resolve().parents[1] / "results" / "irmak_tabnet" / "temporal"
    training, test = temporal_split(preprocess_bookings())
    protocol = pd.DataFrame([dict(train_years="2015-2016", test_year=2017,
                                  training_rows=len(training), test_rows=len(test), threshold=0.5)])
    if args.resume_run is None:
        run_directory = create_run_directory(results_root)
        write_table(protocol, run_directory / "temporal_protocol.csv")
        write_table(parameter_summary(candidates, config), run_directory / "hyperparameters.csv")
    else:
        run_directory = args.resume_run.resolve()
        if not (run_directory / "temporal_protocol.csv").is_file():
            parser.error("--resume-run requires a checkpoint from the full 2015-2016 training protocol.")
        if (run_directory / "test_summary.csv").exists():
            parser.error("This run already has a 2017 test result.")
        pd.testing.assert_frame_equal(pd.read_csv(run_directory / "temporal_protocol.csv"), protocol)

    def checkpoint_folds(scores):
        write_table(scores, run_directory / "cv_fold_scores.csv")

    def checkpoint_candidates(comparison, histories):
        write_table(comparison.sort_values("cv_pr_auc_mean", ascending=False),
                    run_directory / "cv_comparison.csv")
        history_table = pd.concat([history.reset_index().assign(model_fold=label)
                                   for label, history in histories.items()], ignore_index=True)
        write_table(history_table, run_directory / "temporal_learning_history.csv")

    print(f"Temporal results: {run_directory}", flush=True)
    print(protocol.to_string(index=False), flush=True)
    cv_result = compare_temporal_candidates(
        training, candidates, config, on_fold_completed=checkpoint_folds,
        on_candidate_completed=checkpoint_candidates,
        resume_from=run_directory if (run_directory / "cv_fold_scores.csv").is_file() else None,
    )
    write_table(cv_result.cv_comparison, run_directory / "cv_comparison.csv")
    winner = cv_result.cv_comparison.iloc[0]
    parameters = candidates[winner.model]
    epochs = int(winner.final_epochs)
    print(f"Selected {winner.model} at CV AP={winner.cv_pr_auc_mean:.4f}. Refit for {epochs} epochs.", flush=True)
    fitted = fit_model(training, parameters, config, epochs=epochs)
    threshold = 0.5
    write_table(pd.DataFrame([dict(model=winner.model, **parameters, epochs=epochs, threshold=threshold)]),
                run_directory / "selected_model.csv")
    write_table(fitted.history.reset_index(), run_directory / "final_training_history.csv")
    evaluation = pd.DataFrame([
        score_partition(fitted, bookings, name=winner.model, parameters=parameters, experiment="temporal",
                        partition=partition, threshold=threshold, training_rows=len(training))
        for partition, bookings in [("train", training), ("test", test)]
    ])
    write_table(evaluation, run_directory / "model_results.csv")
    importance = fitted.importance()
    write_table(importance.rename_axis("feature").reset_index(), run_directory / "feature_importance.csv")
    export_metric_plots(evaluation, run_directory, show=False)
    plot_feature_importance(importance, "Selected temporal TabNet | top features",
                            run_directory / "temporal_feature_importance.png", show=False)
    write_table(evaluation.loc[evaluation.partition.eq("test")], run_directory / "test_summary.csv")


if __name__ == "__main__":
    main()
