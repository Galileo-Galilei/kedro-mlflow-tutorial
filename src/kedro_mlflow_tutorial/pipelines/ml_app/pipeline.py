"""The ml application is ONE pipeline where each node is tagged with the
pipeline(s) it belongs to:

- ``["training"]``: only used to create the model (fit, split, train, evaluate)
- ``["inference"]``: only used to predict
- ``["training", "inference"]``: shared, so that the data is processed exactly
  the same way at training and at inference time

The ``training`` and ``inference`` pipelines are then filtered from it with
``only_nodes_with_tags`` in ``pipeline_registry.py``.
"""

from kedro.pipeline import Node, Pipeline

from . import nodes

TRAINING = ["training"]
INFERENCE = ["inference"]
SHARED = ["training", "inference"]


def create_pipeline(**kwargs) -> Pipeline:
    preprocessing = Pipeline(
        [
            Node(
                func=nodes.clean_instances,
                inputs="instances",
                outputs="cleaned_instances",
                name="clean_instances",
                tags=SHARED,
            ),
            Node(
                func=nodes.encode_cancellation_policy,
                inputs=["cleaned_instances", "cancellation_policy_mapping"],
                outputs="encoded_instances",
                name="encode_cancellation_policy",
                tags=SHARED,
            ),
            Node(
                func=nodes.fit_preprocessor,
                inputs=[
                    "encoded_instances",
                    "params:numeric_features",
                    "params:categorical_features",
                ],
                outputs="preprocessor",
                name="fit_preprocessor",
                tags=TRAINING,
            ),
            Node(
                func=nodes.apply_preprocessor,
                inputs=["preprocessor", "encoded_instances"],
                outputs="features",
                name="apply_preprocessor",
                tags=SHARED,
            ),
        ]
    )

    training = Pipeline(
        [
            Node(
                func=nodes.prepare_target,
                inputs="labels",
                outputs="target",
                name="prepare_target",
                tags=TRAINING,
            ),
            Node(
                func=nodes.split_data,
                inputs=[
                    "features",
                    "target",
                    "params:test_size",
                    "params:random_state",
                ],
                outputs=["x_train", "x_test", "y_train", "y_test"],
                name="split_data",
                tags=TRAINING,
            ),
            Node(
                func=nodes.train_model,
                inputs=["x_train", "y_train", "params:hyperparameters"],
                outputs=["regressor", "train_loss", "validation_loss"],
                name="train_model",
                tags=TRAINING,
            ),
            Node(
                func=nodes.evaluate_model,
                inputs=["regressor", "x_test", "y_test"],
                outputs="metrics",
                name="evaluate_model",
                tags=TRAINING,
            ),
            Node(
                func=nodes.plot_feature_importance,
                inputs=["regressor", "x_test", "y_test", "params:random_state"],
                outputs="feature_importance",
                name="plot_feature_importance",
                tags=TRAINING,
            ),
        ]
    )

    inference = Pipeline(
        [
            Node(
                func=nodes.predict,
                inputs=["regressor", "features"],
                outputs="log_price",
                name="predict",
                tags=INFERENCE,
            ),
            Node(
                func=nodes.format_predictions,
                inputs=["instances", "log_price", "params:price_rounding"],
                outputs="predictions",
                name="format_predictions",
                tags=INFERENCE,
            ),
        ]
    )

    return preprocessing + training + inference
