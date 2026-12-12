"""MLP with entity embeddings for categorical features (PyTorch).

Instead of one-hot columns, every categorical feature (agent, country, market
segment, ...) gets a small learned vector per category. Categories that behave
alike end up with similar vectors, and rare categories are not thrown away into
one big "infrequent" column.

The model follows the scikit-learn API (fit / predict_proba / get_params), so it
works with GridSearchCV and with run_cv_experiments / run_threshold_experiments
from cv_tuning.py. Wrap it in a one-step Pipeline: Pipeline([("model", ...)]).

It takes the raw feature dataframe (output of split_features_target) and does its
own preprocessing: numerical columns are standardized, categorical columns are
mapped to integer ids. Both are learned from the training data passed to fit.
"""

import copy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

RARE_ID = 0  # id shared by unseen and rare categories


# ------------------------------------------------------------------ preprocessing

def split_column_types(X):
    """Numerical columns are the numeric dtypes; everything else is categorical."""
    numerical = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numerical]
    return numerical, categorical


def fit_category_maps(X, categorical, min_frequency):
    """For each categorical column: {category: id}, ids from 1; rarer ones share RARE_ID."""
    maps = {}
    for column in categorical:
        counts = X[column].astype(str).value_counts()
        kept = counts[counts >= min_frequency].index
        maps[column] = {category: i + 1 for i, category in enumerate(sorted(kept))}
    return maps


def encode_categories(X, categorical, maps):
    """Integer id matrix (rows x categorical columns); unknown or rare -> RARE_ID."""
    ids = np.zeros((len(X), len(categorical)), dtype=np.int64)
    for j, column in enumerate(categorical):
        ids[:, j] = (X[column].astype(str).map(maps[column])
                     .fillna(RARE_ID).astype(np.int64).to_numpy())
    return ids


def fit_scaler(X, numerical):
    values = X[numerical].to_numpy(dtype=np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def scale_numbers(X, numerical, mean, std):
    values = X[numerical].to_numpy(dtype=np.float64)
    return ((values - mean) / std).astype(np.float32)


def embedding_size(n_categories, max_dim):
    """Common rule of thumb: about half the number of categories, capped at max_dim."""
    return int(min(max_dim, max(2, (n_categories + 1) // 2)))


# ------------------------------------------------------------------ model

class EmbeddingMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier: entity embeddings + standardized numbers -> MLP -> probability.

    Parameters
    ----------
    hidden_sizes : neurons per hidden layer, e.g. (128, 64).
    dropout : dropout rate after each hidden layer.
    max_embedding_dim : upper limit for one categorical feature's vector size.
    min_frequency : categories seen fewer times in training share one id.
    class_weight : "balanced" weights the canceled class by the negative/positive
        ratio in the loss (like class_weight / scale_pos_weight); None = no weight.
    learning_rate, weight_decay : Adam settings (weight_decay = L2 regularization).
    batch_size, max_epochs, patience : training loop; training stops when the
        validation ROC-AUC has not improved for `patience` epochs, and the best
        epoch's weights are kept.
    validation_fraction : share of the training data held out for early stopping.
    """

    def __init__(self, hidden_sizes=(128, 64), dropout=0.2, max_embedding_dim=10,
                 min_frequency=10, class_weight="balanced", learning_rate=1e-3,
                 weight_decay=1e-5, batch_size=512, max_epochs=50, patience=5,
                 validation_fraction=0.1, random_state=42, verbose=False):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.max_embedding_dim = max_embedding_dim
        self.min_frequency = min_frequency
        self.class_weight = class_weight
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.verbose = verbose

    # -- preprocessing ----------------------------------------------------------

    def _to_arrays(self, X):
        ids = encode_categories(X, self.categorical_columns_, self.category_maps_)
        numbers = scale_numbers(X, self.numerical_columns_, self.mean_, self.std_)
        return ids, numbers

    # -- network ----------------------------------------------------------------

    def _build_network(self):
        import torch
        from torch import nn

        cardinalities = [len(self.category_maps_[c]) + 1 for c in self.categorical_columns_]
        dims = [embedding_size(n, self.max_embedding_dim) for n in cardinalities]
        n_numbers = len(self.numerical_columns_)
        hidden_sizes = tuple(self.hidden_sizes)
        dropout = self.dropout

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = nn.ModuleList(
                    nn.Embedding(n, d) for n, d in zip(cardinalities, dims)
                )
                layers, width = [], sum(dims) + n_numbers
                for size in hidden_sizes:
                    layers += [nn.Linear(width, size), nn.BatchNorm1d(size),
                               nn.ReLU(), nn.Dropout(dropout)]
                    width = size
                layers.append(nn.Linear(width, 1))
                self.mlp = nn.Sequential(*layers)

            def forward(self, ids, numbers):
                vectors = [emb(ids[:, j]) for j, emb in enumerate(self.embeddings)]
                return self.mlp(torch.cat(vectors + [numbers], dim=1)).squeeze(1)

        self.embedding_dims_ = dims
        return Network()

    def _predict_logits(self, ids, numbers):
        import torch

        self.network_.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(ids), 4096):
                out.append(self.network_(
                    torch.from_numpy(ids[start:start + 4096]),
                    torch.from_numpy(numbers[start:start + 4096]),
                ).numpy())
        return np.concatenate(out)

    # -- scikit-learn API -------------------------------------------------------

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y).astype(np.float32)
        self.classes_ = np.array([0, 1])

        # preprocessing learned from the training data only
        self.numerical_columns_, self.categorical_columns_ = split_column_types(X)
        self.category_maps_ = fit_category_maps(X, self.categorical_columns_, self.min_frequency)
        self.mean_, self.std_ = fit_scaler(X, self.numerical_columns_)
        ids, numbers = self._to_arrays(X)

        # hold out part of the training data for early stopping
        index = np.arange(len(y))
        fit_idx, val_idx = train_test_split(
            index, test_size=self.validation_fraction, stratify=y,
            random_state=self.random_state,
        )
        ids_fit, num_fit, y_fit = (torch.from_numpy(ids[fit_idx]),
                                   torch.from_numpy(numbers[fit_idx]),
                                   torch.from_numpy(y[fit_idx]))
        ids_val, num_val, y_val = ids[val_idx], numbers[val_idx], y[val_idx]

        self.network_ = self._build_network()
        pos_weight = None
        if self.class_weight == "balanced":
            pos_weight = torch.tensor((y_fit == 0).sum().item() / (y_fit == 1).sum().item())
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate,
                                     weight_decay=self.weight_decay)

        best_auc, best_state, epochs_without_gain = -np.inf, None, 0
        self.history_ = []
        for epoch in range(1, self.max_epochs + 1):
            self.network_.train()
            order = rng.permutation(len(y_fit))
            total_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = torch.from_numpy(order[start:start + self.batch_size])
                if len(batch) < 2:  # BatchNorm needs at least 2 rows
                    continue
                optimizer.zero_grad()
                loss = loss_fn(self.network_(ids_fit[batch], num_fit[batch]), y_fit[batch])
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch)

            val_auc = roc_auc_score(y_val, self._predict_logits(ids_val, num_val))
            self.history_.append({"epoch": epoch, "train_loss": total_loss / len(y_fit),
                                  "val_roc_auc": val_auc})
            if self.verbose:
                print(f"epoch {epoch:2d}  loss {total_loss / len(y_fit):.4f}  "
                      f"val ROC-AUC {val_auc:.4f}")

            if val_auc > best_auc + 1e-4:
                best_auc, epochs_without_gain = val_auc, 0
                best_state = copy.deepcopy(self.network_.state_dict())
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= self.patience:
                    break

        self.network_.load_state_dict(best_state)
        self.n_epochs_ = len(self.history_)
        self.best_val_roc_auc_ = best_auc
        return self

    def predict_proba(self, X):
        ids, numbers = self._to_arrays(X)
        p = 1.0 / (1.0 + np.exp(-self._predict_logits(ids, numbers)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # -- interpretation ---------------------------------------------------------

    def embedding_table(self, column):
        """Learned vector of every category of one categorical column (rows = categories)."""
        position = self.categorical_columns_.index(column)
        weights = self.network_.embeddings[position].weight.detach().numpy()
        names = ["(rare / unseen)"] + [None] * (len(weights) - 1)
        for category, i in self.category_maps_[column].items():
            names[i] = category
        return pd.DataFrame(weights, index=names,
                            columns=[f"dim_{k + 1}" for k in range(weights.shape[1])])
