import numpy as np
import pandas as pd
import pytest

from kedro_mlflow_tutorial.pipelines.ml_app.nodes import (
    apply_preprocessor,
    clean_instances,
    encode_cancellation_policy,
    fit_preprocessor,
    format_predictions,
)


@pytest.fixture
def raw_instances():
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "shuttle_type": ["Type V5", "Type F5", "Type V5"],
            "engines": [1.0, np.nan, 3.0],
            "cancellation_policy": ["strict", "flexible", "moderate"],
            "d_check_complete": ["t", "f", "t"],
            "moon_clearance_complete": ["f", "f", "t"],
            "iata_approved": ["t", "t", "f"],
            "company_rating": ["100%", "95%", np.nan],
        }
    )


def test_clean_instances(raw_instances):
    cleaned = clean_instances(raw_instances)
    assert cleaned["d_check_complete"].tolist() == [True, False, True]
    assert cleaned["company_rating"].tolist()[:2] == [1.0, 0.95]
    assert np.isnan(cleaned["company_rating"].iloc[2])
    # the input is not modified: it is shared between several nodes
    assert raw_instances["d_check_complete"].tolist() == ["t", "f", "t"]


def test_encode_cancellation_policy_with_unknown_policy(raw_instances):
    raw_instances.loc[0, "cancellation_policy"] = "super strict"
    encoded = encode_cancellation_policy(
        raw_instances, {"flexible": 0, "moderate": 1, "strict": 2}
    )
    assert np.isnan(encoded["cancellation_policy"].iloc[0])
    assert encoded["cancellation_policy"].tolist()[1:] == [0, 1]


def test_preprocessor_handles_missing_values_and_unknown_categories(raw_instances):
    preprocessor = fit_preprocessor(
        raw_instances,
        numeric_features=["engines"],
        categorical_features=["shuttle_type"],
    )
    new_instances = raw_instances.assign(
        shuttle_type=["Type V5", "Type ZZ", "Type F5"], engines=[np.nan, 2.0, 1.0]
    )
    features = apply_preprocessor(preprocessor, new_instances)
    assert features.columns.tolist() == [
        "engines",
        "shuttle_type_Type F5",
        "shuttle_type_Type V5",
    ]
    assert not features.isna().any().any()
    assert features["engines"].iloc[0] == raw_instances["engines"].median()
    # an unknown category is encoded as zeros
    assert features.iloc[1, 1:].tolist() == [0.0, 0.0]


def test_format_predictions(raw_instances):
    predictions = format_predictions(
        raw_instances.set_index(pd.Index([10, 11, 12])),
        log_price=np.log([1234.567, 10.0, 99.99]),
        rounding=1,
    )
    assert predictions["id"].tolist() == [1, 2, 3]
    assert predictions["predicted_price"].tolist() == [1234.6, 10.0, 100.0]
