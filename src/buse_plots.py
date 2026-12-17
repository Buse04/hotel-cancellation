"""Figures for Buse's models (Logistic Regression, XGBoost, MLP).

Every function returns the matplotlib figure and saves it as a PNG under
results/figures/<folder>/ when a folder is given, so the notebooks keep the
plots and the repository keeps the image files. The figures folder contains
only PNG images; result tables (CSV) stay directly in results/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# One color per meaning, used in every figure
BLUE = "#2a78d6"      # unweighted model / not canceled / lowers cancellation risk
ORANGE = "#eb6834"    # class-weighted model / canceled / raises cancellation risk
GRAY = "#8a8a85"      # reference lines (random guess, base rate)
INK = "#2b2b28"       # text
PURPLE = "#6250d6"    # temporal (2017) test set

plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c9c8c1",
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "grid.color": "#e6e5df",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


def save_figure(fig, folder, name):
    """Save a figure as results/figures/<folder>/<name>.png and return the path."""
    if folder is None:
        return None
    output_dir = FIGURES_DIR / folder
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path


# ---------------------------------------------------------------- tuning

def load_validation_results(results_file="results_buse.csv"):
    """Validation rows from the results CSV; repeated runs keep the latest row."""
    results = pd.read_csv(RESULTS_DIR / results_file)
    results = results[results["split"] == "validation"]
    return results.drop_duplicates(subset="model", keep="last")


def plot_logreg_tuning(results_file="results_buse.csv", folder=None):
    """F1 and ROC-AUC for each C, with and without class weighting."""
    results = load_validation_results(results_file)
    pattern = r"LogReg C=(?P<C>[\d.]+) cw=(?P<cw>\w+)"
    parsed = results["model"].str.extract(pattern).dropna()
    data = results.loc[parsed.index].join(parsed)
    data["C"] = data["C"].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in [(axes[0], "f1", "F1"), (axes[1], "roc_auc", "ROC-AUC")]:
        for cw, color, name in [("None", BLUE, "no class weight"), ("balanced", ORANGE, "class_weight='balanced'")]:
            rows = data[data["cw"] == cw].sort_values("C")
            ax.plot(rows["C"], rows[metric], marker="o", markersize=7, linewidth=2, color=color, label=name)
            last = rows.iloc[-1]
            # When the two lines end at almost the same value, push the labels apart
            close = abs(data[data["C"] == last["C"]][metric].diff().iloc[-1]) < 0.01
            dy = (7 if cw == "balanced" else -7) if close else 0
            ax.annotate(f"{last[metric]:.3f}", (last["C"], last[metric]), textcoords="offset points",
                        xytext=(8, dy), va="center", fontsize=9, color=color)
        ax.set_xscale("log")
        ax.set_xticks(sorted(data["C"].unique()))
        ax.set_xticklabels([f"{c:g}" for c in sorted(data["C"].unique())])
        ax.set_xlabel("C (regularization strength; smaller = stronger)")
        ax.set_ylabel(f"Validation {label}")
        ax.set_title(f"Validation {label}")
        ax.grid(axis="y")
    # Same 0.15-wide window on both panels, so differences are shown at their true size
    axes[0].set_ylim(0.55, 0.70)
    axes[1].set_ylim(0.80, 0.95)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Logistic Regression tuning: class weighting matters, C does not", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(fig, folder, "logreg_tuning")
    return fig


def plot_xgboost_tuning(results_file="results_buse.csv", folder=None):
    """Validation F1 for every depth / learning-rate setting, with and without scale_pos_weight."""
    results = load_validation_results(results_file)
    pattern = r"XGBoost depth=(?P<depth>\d+) lr=(?P<lr>[\d.]+) spw=(?P<spw>[\d.]+)"
    parsed = results["model"].str.extract(pattern).dropna()
    data = results.loc[parsed.index].join(parsed)
    data["spw"] = data["spw"].astype(float)
    data["setting"] = "depth " + data["depth"] + ", lr " + data["lr"]
    settings = (data[["depth", "lr", "setting"]].drop_duplicates()
                .sort_values(["depth", "lr"], key=lambda s: s.astype(float))["setting"].tolist())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(settings))
    for ax, metric, label, limits in [(axes[0], "f1", "F1", (0.65, 0.75)), (axes[1], "roc_auc", "ROC-AUC", (0.87, 0.97))]:
        for weighted, color, name in [(False, BLUE, "scale_pos_weight = 1"),
                                      (True, ORANGE, "scale_pos_weight ≈ 2.62 (balanced)")]:
            rows = data[(data["spw"] > 1) == weighted].set_index("setting").reindex(settings)
            ax.plot(x, rows[metric], marker="o", markersize=7, linewidth=2, color=color, label=name)
            ends = data[data["setting"] == settings[-1]][metric]
            dy = (7 if weighted else -7) if ends.max() - ends.min() < 0.01 else 0
            ax.annotate(f"{rows[metric].iloc[-1]:.3f}", (x[-1], rows[metric].iloc[-1]),
                        textcoords="offset points", xytext=(8, dy), va="center", fontsize=9, color=color)
        ax.set_ylim(*limits)
        ax.set_xlim(-0.3, len(settings) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(settings, rotation=30, ha="right")
        ax.set_xlabel("Setting (simpler → more complex)")
        ax.set_ylabel(f"Validation {label}")
        ax.set_title(f"Validation {label}")
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("XGBoost tuning: deeper trees help; class weighting raises F1 but not ROC-AUC",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(fig, folder, "xgboost_tuning")
    return fig


# ---------------------------------------------------------------- final model

def plot_confusion_matrix(y_true, y_prob, title, folder=None, name="confusion_matrix", threshold=0.5):
    """Confusion matrix with counts and row percentages at the given threshold."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_share = matrix / matrix.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    labels = ["Not canceled", "Canceled"]
    for i in range(2):
        for j in range(2):
            color = "white" if row_share[i, j] > 0.55 else INK
            ax.text(j, i, f"{matrix[i, j]:,}\n({row_share[i, j]:.0%})", ha="center", va="center",
                    fontsize=12, color=color)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


def plot_roc_pr(y_true, y_prob, model_name, folder=None, name="roc_pr_curves"):
    """ROC curve and precision-recall curve of one model, with reference lines."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    base_rate = np.mean(y_true)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color=BLUE, linewidth=2, label=f"{model_name} (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color=GRAY, linestyle="--", linewidth=1, label="Random guess (AUC = 0.5)")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve",
                xlim=(0, 1), ylim=(0, 1.01))
    axes[1].plot(recall, precision, color=BLUE, linewidth=2, label=f"{model_name} (AP = {ap:.3f})")
    axes[1].axhline(base_rate, color=GRAY, linestyle="--", linewidth=1,
                    label=f"Base rate ({base_rate:.1%} canceled)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve",
                xlim=(0, 1), ylim=(0, 1.01))
    for ax in axes:
        ax.grid(True)
        ax.legend(frameon=False, loc="lower right" if ax is axes[0] else "lower left", fontsize=9)
    fig.suptitle(f"{model_name} on the test set", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


# ---------------------------------------------------------------- feature importance

def original_column(encoded_name, columns):
    """Map an encoded feature name (e.g. 'cat__country_prt') to its original column."""
    name = encoded_name.split("__", 1)[-1]
    matches = [c for c in columns if name == c or name.startswith(c + "_")]
    return max(matches, key=len) if matches else name


def logreg_coefficients(pipeline):
    """Coefficients of a fitted Logistic Regression pipeline, indexed by encoded feature name."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pipeline.named_steps["model"].coef_[0]
    return pd.Series(coefficients, index=[n.split("__", 1)[-1] for n in names])


def plot_logreg_coefficients(pipeline, folder=None, top_n=20, name="logreg_coefficients"):
    """Largest positive and negative coefficients (on standardized / one-hot features)."""
    coefficients = logreg_coefficients(pipeline)
    top = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index[:top_n])
    top = top.sort_values()

    fig, ax = plt.subplots(figsize=(9, 0.33 * top_n + 1.5))
    colors = [ORANGE if v > 0 else BLUE for v in top]
    ax.barh(top.index, top.values, color=colors, height=0.7)
    for y, value in enumerate(top.values):
        ax.text(value + (0.05 if value >= 0 else -0.05), y, f"{value:+.2f}",
                va="center", ha="left" if value >= 0 else "right", fontsize=9, color=INK)
    ax.axvline(0, color=GRAY, linewidth=1)
    span = top.abs().max() * 1.25
    ax.set_xlim(-span, span)
    ax.set_xlabel("Coefficient (log-odds)   ←  lowers cancellation risk  |  raises cancellation risk  →")
    ax.set_title(f"Logistic Regression: feature importance (top {top_n} coefficients)")
    ax.grid(axis="x")
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


def tree_importance_by_column(pipeline, original_columns):
    """Model feature importances summed over the one-hot columns of each original feature."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    grouped = pd.Series(importances, index=[original_column(n, original_columns) for n in names])
    grouped = grouped.groupby(level=0).sum()
    return (grouped / grouped.sum()).sort_values(ascending=False)


def plot_tree_importance(pipeline, original_columns, model_name, folder=None, top_n=15,
                         name="feature_importance"):
    """Horizontal bar chart of the most important original features."""
    importance = tree_importance_by_column(pipeline, original_columns).head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8.5, 0.36 * top_n + 1.4))
    ax.barh(importance.index, importance.values, color=BLUE, height=0.7)
    for y, value in enumerate(importance.values):
        ax.text(value + 0.003, y, f"{value:.1%}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, importance.max() * 1.18)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of total importance (one-hot columns summed per feature)")
    ax.set_title(f"{model_name}: top {top_n} features")
    ax.grid(axis="x")
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


# ---------------------------------------------------------------- comparison

def plot_test_comparison(results_file="results_buse.csv", folder=None, name="test_comparison"):
    """Test-set F1, ROC-AUC, precision and recall of every final model in the results CSV."""
    results = pd.read_csv(RESULTS_DIR / results_file)
    test = results[results["split"] == "random_test"].drop_duplicates(subset="model", keep="last")
    metrics = ["f1", "roc_auc", "precision", "recall"]
    labels = ["F1", "ROC-AUC", "Precision", "Recall"]
    palette = [BLUE, ORANGE, "#1baf7a", "#6250d6"]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(metrics))
    width = 0.8 / len(test)
    for i, (_, row) in enumerate(test.iterrows()):
        values = row[metrics].astype(float).values
        bars = ax.bar(x + (i - (len(test) - 1) / 2) * width, values, width - 0.03,
                      color=palette[i % len(palette)], label=row["model"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score on the test set")
    ax.set_title("Final models on the random test set")
    ax.legend(frameon=False, ncol=len(test), loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="y")
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


def plot_random_vs_temporal(model_name, results_file="results_buse.csv", folder=None,
                            name="random_vs_temporal"):
    """One model's test scores on the random split and on the 2017 (temporal) test set."""
    results = pd.read_csv(RESULTS_DIR / results_file)
    rows = results[results["model"] == model_name].drop_duplicates(subset="split", keep="last")
    rows = rows.set_index("split")
    metrics = ["f1", "roc_auc", "precision", "recall"]
    labels = ["F1", "ROC-AUC", "Precision", "Recall"]
    splits = [("random_test", "Random split", BLUE), ("temporal_test", "Train 2015–16, test 2017", PURPLE)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(metrics))
    width = 0.38
    for i, (split, label, color) in enumerate(splits):
        values = rows.loc[split, metrics].astype(float).values
        bars = ax.bar(x + (i - 0.5) * width, values, width - 0.03, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score on the test set")
    ax.set_title(f"{model_name}: random split vs. 2017 test")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="y")
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


# ---------------------------------------------------------------- split experiments

EXPERIMENTS = [
    ("random", "Random\n72k train"),
    ("size_matched", "Size-matched\n54k train"),
    ("temporal", "Temporal\n54k train, test 2017"),
]
MODEL_COLORS = {"Logistic Regression": BLUE, "XGBoost": ORANGE,
                "MLP": "#1f9e89", "Embedding MLP": "#8a5cd6"}


def plot_split_comparison(results_file="results_buse_cv.csv", folder=None,
                          name="split_comparison"):
    """Test F1 and ROC-AUC of each model on the random, size-matched and temporal splits.

    Random vs size-matched shows the effect of training-set size;
    size-matched vs temporal (same size) shows the effect of time.
    """
    results = pd.read_csv(RESULTS_DIR / results_file)
    results = results.drop_duplicates(subset=["model", "split"], keep="last")
    models = {m: c for m, c in MODEL_COLORS.items() if m in set(results["model"])}
    show_values = len(models) <= 2  # with more lines the numbers would overlap
    x = np.arange(len(EXPERIMENTS))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, metric, label, ylim in [
        (axes[0], "f1", "F1", (0.58, 0.76)),
        (axes[1], "roc_auc", "ROC-AUC", (0.80, 0.94)),
    ]:
        ax.axvspan(1.5, 2.5, color="#f1efe9", zorder=0)
        series = {}
        for model in models:
            rows = results[results["model"] == model].set_index("split")
            series[model] = [rows.loc[f"{exp}_test", metric] for exp, _ in EXPERIMENTS]
        offset = (ylim[1] - ylim[0]) * 0.03
        for model, color in models.items():
            values = series[model]
            ax.plot(x, values, "-o", color=color, linewidth=2, markersize=8, label=model)
            for i, value in enumerate(values if show_values else []):
                others = [series[m][i] for m in series if m != model]
                below = any(value < o for o in others)
                ax.text(x[i], value - offset if below else value + offset, f"{value:.3f}",
                        ha="center", va="top" if below else "bottom", fontsize=9, color=color)
        ax.set_xticks(x, [lbl for _, lbl in EXPERIMENTS])
        ax.set_xlim(-0.4, 2.4)
        ax.set_ylim(*ylim)
        ax.set_ylabel(f"Test {label}")
        ax.set_title(f"Test {label}")
        ax.grid(axis="y")
    axes[1].text(2, 0.805, "same size,\nonly time differs", ha="center", va="bottom",
                 fontsize=9, color=GRAY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(models), loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Smaller training set barely matters; testing on 2017 does",
                 fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, folder, name)
    return fig


def plot_cv_vs_test(summary_files=None, metric="roc_auc", folder=None, name="cv_vs_test"):
    """5-fold CV score next to the test score for each model and split.

    On the temporal split the CV folds come from 2015–2016 only, so the CV score
    cannot see the drift and overestimates the 2017 test score.
    """
    if summary_files is None:
        summary_files = {"Logistic Regression": "cv_summary_logreg.csv",
                         "XGBoost": "cv_summary_xgboost.csv",
                         "MLP": "cv_summary_mlp.csv",
                         "Embedding MLP": "cv_summary_embedding_mlp.csv"}
        summary_files = {m: f for m, f in summary_files.items()
                         if (RESULTS_DIR / f).is_file()}
    label = {"roc_auc": "ROC-AUC", "f1": "F1"}[metric]
    exp_names = {"random": "Random", "size_matched": "Size-matched", "temporal": "Temporal"}

    rows = []
    for model, file in summary_files.items():
        summary = pd.read_csv(RESULTS_DIR / file)
        for _, r in summary.iterrows():
            rows.append((f"{model} · {exp_names[r['experiment']]}",
                         r[f"cv_{metric}"], r[f"test_{metric}"], r["experiment"] == "temporal"))
    rows = rows[::-1]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, (lbl, cv, test, is_temporal) in enumerate(rows):
        color = PURPLE if is_temporal else BLUE
        ax.plot([cv, test], [i, i], color="#c9c8c1", linewidth=2, zorder=1)
        ax.scatter(cv, i, s=70, facecolor="white", edgecolor=GRAY, linewidth=1.8, zorder=2,
                   label="5-fold CV (training years)" if i == 0 else None)
        ax.scatter(test, i, s=70, color=color, zorder=3)
        ax.text(test - 0.004 if test < cv else test + 0.004, i, f"{test:.3f}",
                va="center", ha="right" if test < cv else "left", fontsize=9, color=color)
    ax.scatter([], [], s=70, color=BLUE, label="Test, random / size-matched")
    ax.scatter([], [], s=70, color=PURPLE, label="Test 2017, temporal")
    all_values = [v for r in rows for v in r[1:3]]
    ax.set_xlim(min(all_values) - 0.02, max(all_values) + 0.015)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel(label)
    ax.set_title(f"CV {label} vs. test {label}: CV cannot see the drift to 2017")
    ax.grid(axis="x")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, -0.32), ncol=3, fontsize=9)
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


# ---------------------------------------------------------------- embedding maps

def embedding_map_data(model, column, X, y, min_bookings=0):
    """2D PCA coordinates of a column's learned embeddings, with each category's
    cancellation rate and booking count in the data the model was trained on.

    min_bookings drops small categories: their vectors are barely updated during
    training and stay close to their random starting values."""
    from sklearn.decomposition import PCA

    model = model[-1] if hasattr(model, "steps") else model
    table = model.embedding_table(column).drop(index="(rare / unseen)")
    counts = X[column].astype(str).value_counts()
    table = table[[counts.get(c, 0) >= min_bookings for c in table.index]]
    coords = PCA(n_components=2, random_state=42).fit_transform(table.to_numpy())
    stats = (pd.DataFrame({"category": X[column].astype(str).to_numpy(),
                           "canceled": np.asarray(y)})
             .groupby("category")["canceled"].agg(cancel_rate="mean", bookings="size"))
    data = pd.DataFrame(coords, index=table.index, columns=["pc1", "pc2"]).join(stats)
    return data.dropna()


def plot_embedding_map(model, column, X, y, folder=None, label_top=12, name=None,
                       min_bookings=0):
    """Scatter of a categorical column's learned embeddings (PCA to 2D).

    Color = the category's real cancellation rate (blue below average, orange
    above), size = number of bookings. The model never saw these rates directly,
    so if colors cluster, the embeddings have learned a meaningful grouping.
    """
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    data = embedding_map_data(model, column, X, y, min_bookings)
    average = float(np.mean(y))
    cmap = LinearSegmentedColormap.from_list("cancel", [BLUE, "#e9e7e1", ORANGE])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=average, vmax=1.0)
    sizes = 20 + 380 * np.sqrt(data["bookings"] / data["bookings"].max())

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    points = ax.scatter(data["pc1"], data["pc2"], s=sizes, c=data["cancel_rate"],
                        cmap=cmap, norm=norm, edgecolor=INK, linewidth=0.4, alpha=0.9)
    right_edge = data["pc1"].min() + 0.6 * (data["pc1"].max() - data["pc1"].min())
    for category, row in data.nlargest(label_top, "bookings").iterrows():
        on_right = row["pc1"] > right_edge  # labels of right-hand points go to the left
        ax.annotate(f"{category} ({row['cancel_rate']:.0%})", (row["pc1"], row["pc2"]),
                    xytext=(-6 if on_right else 6, 4), textcoords="offset points",
                    ha="right" if on_right else "left", fontsize=8.5, color=INK)
    bar = fig.colorbar(points, ax=ax, shrink=0.8)
    bar.set_label(f"Cancellation rate (average {average:.0%})")
    bar.ax.axhline(average, color=INK, linewidth=1)
    corrs = [abs(np.corrcoef(data[pc], data["cancel_rate"])[0, 1]) for pc in ("pc1", "pc2")]
    best_pc = int(np.argmax(corrs)) + 1
    ax.set_xlabel("Embedding component 1 (PCA)")
    ax.set_ylabel("Embedding component 2 (PCA)")
    ax.set_title(f"Learned embeddings: {column} ({len(data)} categories)\n"
                 f"|correlation| of component {best_pc} with cancellation rate: {max(corrs):.2f}",
                 fontsize=11)
    ax.grid(alpha=0.4)
    ax.margins(x=0.18, y=0.1)
    note = f" Only categories with at least {min_bookings} bookings." if min_bookings else ""
    fig.text(0.01, 0.01, f"Point size = bookings. Labels: the {label_top} largest categories.{note}",
             fontsize=8, color=GRAY)
    fig.tight_layout()
    default_name = f"embedding_map_{column}" + (f"_min{min_bookings}" if min_bookings else "")
    save_figure(fig, folder, name or default_name)
    return fig, data


# ---------------------------------------------------------------- final analysis

def plot_permutation_importance(table=None, results_file="permutation_importance_buse.csv",
                                top_n=12, folder=None, name="permutation_importance"):
    """Heatmap: drop in test ROC-AUC when a feature is shuffled, for every model.

    The same measure for all four models, so rows can be compared across columns.
    Features are ordered by their average importance over the models.
    """
    if table is None:
        table = pd.read_csv(RESULTS_DIR / results_file)
    wide = table.pivot(index="feature", columns="model", values="importance")
    wide = wide[[m for m in MODEL_COLORS if m in wide.columns]]
    wide = wide.loc[wide.mean(axis=1).sort_values(ascending=False).index[:top_n]]

    fig, ax = plt.subplots(figsize=(2.0 + 1.6 * wide.shape[1], 0.45 * top_n + 1.6))
    vmax = max(wide.to_numpy().max(), 0.01)
    image = ax.imshow(wide.clip(lower=0).to_numpy(), cmap="Blues", vmin=0, vmax=vmax,
                      aspect="auto")
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            value = wide.iat[i, j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if value > 0.6 * vmax else INK)
    ax.set_xticks(range(wide.shape[1]), wide.columns, rotation=0)
    ax.set_yticks(range(wide.shape[0]), wide.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("Drop in test ROC-AUC when shuffled")
    ax.set_title(f"Permutation importance: top {top_n} features, all models",
                 fontweight="bold")
    fig.tight_layout()
    save_figure(fig, folder, name)
    return fig


def plot_ablation(table=None, results_file="ablation_buse.csv", metric="roc_auc",
                  folder=None, name="leakage_ablation"):
    """Test score of each model with all features and without the suspected leaky ones."""
    if table is None:
        table = pd.read_csv(RESULTS_DIR / results_file)
    feature_sets = list(dict.fromkeys(table["features"]))
    experiments = list(dict.fromkeys(table["experiment"]))
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    label = {"roc_auc": "ROC-AUC", "f1": "F1"}[metric]
    tick_labels = {"all features": "All features",
                   "without arrival-time features": "Without parking,\nassigned room,\nbooking changes",
                   "without arrival-time features and country": "... and\nwithout country"}

    fig, axes = plt.subplots(1, len(experiments), figsize=(5.6 * len(experiments), 4.8),
                             sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(feature_sets))
    for ax, experiment in zip(axes, experiments):
        part = table[table["experiment"] == experiment]
        ends = []
        for model in models:
            values = (part[part["model"] == model].set_index("features")
                      .loc[feature_sets, metric].to_numpy())
            ax.plot(x, values, "-o", color=MODEL_COLORS[model], linewidth=2, markersize=7,
                    label=model)
            ends.append((values[-1], values[-1] - values[0], MODEL_COLORS[model]))
        # change labels at the right end, pushed apart so they do not overlap
        ends.sort()
        low, high = table[metric].min(), table[metric].max()
        gap = 0.045 * (high - low)
        positions = []
        for value, _, _ in ends:
            positions.append(value if not positions else max(value, positions[-1] + gap))
        for (value, change, color), y in zip(ends, positions):
            ax.text(x[-1] + 0.1, y, f"{change:+.3f}", va="center", fontsize=9, color=color)
        ax.set_xticks(x, [tick_labels.get(f, f) for f in feature_sets], fontsize=9)
        ax.set_xlim(-0.3, len(feature_sets) - 0.4)
        ax.set_title({"random": "Random split", "temporal": "Temporal split (test 2017)",
                      "size_matched": "Size-matched split"}.get(experiment, experiment))
        ax.grid(axis="y")
    axes[0].set_ylabel(f"Test {label}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(models), loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Leakage ablation: test {label} without the suspected features "
                 f"(number = change vs. all features)", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(fig, folder, name)
    return fig
