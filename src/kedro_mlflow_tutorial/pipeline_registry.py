"""Project pipelines."""

from importlib.metadata import version
from pathlib import Path

from kedro.pipeline import Pipeline
from kedro_mlflow.pipeline import pipeline_ml_factory

from kedro_mlflow_tutorial.pipelines import etl_app, ml_app, user_app

# The libraries needed to load the model and predict with it, pinned to the
# versions used at training time. They are logged with the model, so that it can
# be served in a fresh environment.
INFERENCE_REQUIREMENTS = [
    "kedro",
    "kedro-datasets",
    "kedro-mlflow",
    "pandas",
    "scikit-learn",
    "fastapi",  # pinned to a version compatible with the scoring server of mlflow 2.x
]


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    etl_pipeline = etl_app.create_pipeline()
    ml_pipeline = ml_app.create_pipeline()
    inference_pipeline = ml_pipeline.only_nodes_with_tags("inference")

    # Bind the training and the inference pipelines: at the end of each run of the
    # training pipeline, kedro-mlflow logs the inference pipeline as a mlflow model,
    # with all the artifacts created by the training it needs (the preprocessor,
    # the model, the cancellation policy mapping).
    training_pipeline = pipeline_ml_factory(
        training=ml_pipeline.only_nodes_with_tags("training"),
        inference=inference_pipeline,
        input_name="instances",
        log_model_kwargs={
            "artifact_path": "shuttle_price_model",
            "signature": "auto",
            # the inference pipeline calls the functions of this project:
            # ship its code with the model instead of requiring it to be installed
            "code_paths": [str(Path(__file__).parent)],
            "pip_requirements": [
                f"{lib}=={version(lib)}" for lib in INFERENCE_REQUIREMENTS
            ],
        },
    )

    return {
        "etl_instances": etl_pipeline.only_nodes_with_tags("etl_instances"),
        "etl_labels": etl_pipeline.only_nodes_with_tags("etl_labels"),
        "training": training_pipeline,
        "inference": inference_pipeline,
        "user_app": user_app.create_pipeline(),
        "__default__": etl_pipeline,
    }
