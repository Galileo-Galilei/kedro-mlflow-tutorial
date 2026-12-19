"""Nodes of the ml application.

Each section matches one of the use cases described in the README. The tag of
each node in ``pipeline.py`` says whether it belongs to the ``training``
pipeline, to the ``inference`` pipeline, or to both.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import max_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# 1. Deterministic preprocessing with no parameter -> ["training", "inference"]
# ---------------------------------------------------------------------------


def _is_true(x: pd.Series) -> pd.Series:
    return x == "t"


def _parse_percentage(x: pd.Series) -> pd.Series:
    return x.str.replace("%", "").astype(float) / 100


def _parse_money(x: pd.Series) -> pd.Series:
    return x.str.replace("$", "").str.replace(",", "").astype(float)


def clean_instances(instances: pd.DataFrame) -> pd.DataFrame:
    """Converts the raw strings sent by the user to usable types: ``"t"`` / ``"f"``
    to booleans and ``"95%"`` to ``0.95``.

    Args:
        instances: Raw instances, as created by the etl application or sent by
            the end user at prediction time.

    Returns:
        The cleaned instances.
    """
    instances = instances.copy()
    for column in ["d_check_complete", "moon_clearance_complete", "iata_approved"]:
        instances[column] = _is_true(instances[column])
    instances["company_rating"] = _parse_percentage(instances["company_rating"])
    return instances


# ---------------------------------------------------------------------------
# 2. Deterministic preprocessing with a resource shared between training and
#    inference, persisted in the catalog -> ["training", "inference"]
# ---------------------------------------------------------------------------


def encode_cancellation_policy(
    instances: pd.DataFrame, policy_mapping: dict[str, int]
) -> pd.DataFrame:
    """Converts the cancellation policy to how restrictive it is, with a mapping
    which comes from business knowledge, not from the data.

    Args:
        instances: Cleaned instances.
        policy_mapping: Rank of each cancellation policy, e.g. ``{"flexible": 0}``.

    Returns:
        The instances with a numeric ``cancellation_policy``. An unknown policy
        becomes missing and is imputed later.
    """
    instances = instances.copy()
    instances["cancellation_policy"] = instances["cancellation_policy"].map(
        policy_mapping
    )
    return instances


# ---------------------------------------------------------------------------
# 3. Preprocessing with an object fitted on data: fitting it is
#    ["training"] only, applying it is ["training", "inference"]
# ---------------------------------------------------------------------------


def fit_preprocessor(
    instances: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Fits the feature engineering on the training data: the medians used to fill
    the missing values, and the categories of the one hot encoding.

    Args:
        instances: Instances to fit the preprocessor on.
        numeric_features: Columns where missing values are filled with the median.
        categorical_features: Columns to one hot encode. A category unknown at
            training time is encoded as zeros instead of failing.

    Returns:
        The fitted preprocessor. It must be persisted in the catalog to be reused
        by the inference pipeline.
    """
    preprocessor = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor.fit(instances)


def apply_preprocessor(
    preprocessor: ColumnTransformer, instances: pd.DataFrame
) -> pd.DataFrame:
    """Applies the fitted preprocessor, in both training and inference."""
    return preprocessor.transform(instances)


# ---------------------------------------------------------------------------
# 4. Training specific operations -> ["training"]
# ---------------------------------------------------------------------------


def prepare_target(labels: pd.DataFrame) -> pd.Series:
    """Converts the raw price (``"$1,325.0"``) to a number. The model learns the
    logarithm of the price, which is converted back in the post processing."""
    return np.log(_parse_money(labels["price"]))


def split_data(
    features: pd.DataFrame, target: pd.Series, test_size: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Splits the data into a training set and a test set."""
    return train_test_split(
        features, target, test_size=test_size, random_state=random_state
    )


def train_model(
    x_train: pd.DataFrame, y_train: pd.Series, hyperparameters: dict
) -> tuple[HistGradientBoostingRegressor, list[float], list[float]]:
    """Trains a gradient boosting model with early stopping.

    Returns:
        The trained model, and its loss on the training and validation data at
        each boosting iteration (they are logged in mlflow as metric histories).
    """
    model = HistGradientBoostingRegressor(
        early_stopping=True, scoring="loss", **hyperparameters
    )
    model.fit(x_train, y_train)
    # sklearn stores the scores, which are the opposite of the loss
    train_loss = (-model.train_score_).tolist()
    validation_loss = (-model.validation_score_).tolist()
    return model, train_loss, validation_loss


# ---------------------------------------------------------------------------
# 5. Post training analysis, logged in mlflow -> ["training"]
# ---------------------------------------------------------------------------


def evaluate_model(
    model: HistGradientBoostingRegressor, x_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, dict[str, float]]:
    """Computes the performance of the model on the test set, in dollars."""
    y_pred = np.exp(model.predict(x_test))
    y_true = np.exp(y_test)
    return {
        "r2_score": {"value": r2_score(y_true, y_pred), "step": 0},
        "mae": {"value": mean_absolute_error(y_true, y_pred), "step": 0},
        "max_error": {"value": max_error(y_true, y_pred), "step": 0},
    }


def plot_feature_importance(
    model: HistGradientBoostingRegressor,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int,
) -> matplotlib.figure.Figure:
    """Plots the 20 most important features, by permutation on the test set."""
    importance = permutation_importance(
        model, x_test, y_test, n_repeats=5, random_state=random_state
    )
    importance = (
        pd.Series(importance.importances_mean, index=x_test.columns)
        .sort_values()
        .tail(20)
    )
    fig, ax = plt.subplots(figsize=(8, 8))
    importance.plot.barh(ax=ax)
    ax.set_title("Permutation importance on the test set")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Prediction and post processing -> ["inference"]
# ---------------------------------------------------------------------------


def predict(model: HistGradientBoostingRegressor, features: pd.DataFrame) -> np.ndarray:
    """Predicts the logarithm of the price."""
    return model.predict(features)


def format_predictions(
    instances: pd.DataFrame, log_price: np.ndarray, rounding: int
) -> pd.DataFrame:
    """Converts the predictions back to the business unit (dollars) and identifies
    each prediction with the ``id`` of the shuttle sent by the user.

    Args:
        instances: The raw instances, to get the ``id`` of the shuttles.
        log_price: The predictions of the model.
        rounding: Number of decimals of the price. As a parameter of the
            inference pipeline, it can be changed by the end user at prediction
            time.

    Returns:
        One predicted price per shuttle.
    """
    return pd.DataFrame(
        {
            "id": instances["id"].to_numpy(),
            "predicted_price": np.round(np.exp(log_price), rounding),
        }
    )
