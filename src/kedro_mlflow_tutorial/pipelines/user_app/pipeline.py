from kedro.pipeline import Node, Pipeline

from .nodes import predict_with_mlflow


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=predict_with_mlflow,
                inputs=["pipeline_inference_model", "instances"],
                outputs="user_app_predictions",
                name="predict_with_mlflow",
                tags=["user_app"],
            )
        ]
    )
