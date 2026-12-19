"""End to end test of the tutorial: it runs the commands of the README in a copy
of the project and checks what the user is supposed to see."""

import shutil
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project

PROJECT_ROOT = Path(__file__).parents[1]


@pytest.fixture
def project_path(tmp_path, monkeypatch):
    """A copy of the project with only the versioned files: the runs, the data and
    the mlflow database are created in a temporary folder."""
    shutil.copy(PROJECT_ROOT / "pyproject.toml", tmp_path)
    shutil.copytree(
        PROJECT_ROOT / "src",
        tmp_path / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
    )
    shutil.copytree(PROJECT_ROOT / "conf" / "base", tmp_path / "conf" / "base")
    shutil.copy(PROJECT_ROOT / "conf" / "logging.yml", tmp_path / "conf")
    (tmp_path / "conf" / "local").mkdir()
    shutil.copytree(PROJECT_ROOT / "data" / "01_raw", tmp_path / "data" / "01_raw")
    monkeypatch.chdir(tmp_path)
    bootstrap_project(tmp_path)
    return tmp_path


def run(project_path: Path, pipeline: str, runtime_params: dict | None = None):
    with KedroSession.create(
        project_path=project_path, runtime_params=runtime_params
    ) as session:
        session.run(pipeline_names=[pipeline])


def test_tutorial(project_path):
    # 1. create the data
    run(project_path, "etl_instances")
    run(project_path, "etl_labels")
    instances = pd.read_parquet(project_path / "data/03_primary/instances.parquet")
    assert "price" not in instances.columns

    # 2. train: the inference pipeline is logged as a mlflow model
    run(project_path, "training")
    mlflow.set_tracking_uri(f"sqlite:///{(project_path / 'mlflow.db').as_posix()}")
    experiment = mlflow.get_experiment_by_name("kedro_mlflow_tutorial")
    (training_run,) = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id], output_format="list"
    )
    assert training_run.info.run_name == "training"
    assert {"train_loss", "validation_loss", "metrics.r2_score"} <= set(
        training_run.data.metrics
    )
    client = mlflow.MlflowClient()
    assert len(client.get_metric_history(training_run.info.run_id, "train_loss")) > 1
    assert [a.path for a in client.list_artifacts(training_run.info.run_id)] == [
        "feature_importance.png"
    ]
    (logged_model,) = mlflow.search_logged_models(
        experiment_ids=[experiment.experiment_id], output_format="list"
    )
    assert logged_model.name == "shuttle_price_model"
    assert logged_model.source_run_id == training_run.info.run_id
    model_uri = f"models:/{logged_model.model_id}"

    # 3. predict with the model from python, from the raw instances
    model = mlflow.pyfunc.load_model(model_uri)
    predictions = model.predict(instances)
    assert list(predictions.columns) == ["id", "predicted_price"]
    assert predictions["id"].tolist() == instances["id"].tolist()
    assert (predictions["predicted_price"] > 0).all()

    # the parameters of the inference pipeline can be changed at prediction time
    rounded = model.predict(instances.head(5), params={"price_rounding": -2})
    assert (rounded["predicted_price"] % 100 == 0).all()

    # 4. the user app uses the model logged in mlflow...
    run(project_path, "user_app", runtime_params={"model_uri": model_uri})
    user_app_predictions = pd.read_csv(
        project_path / "data/08_reporting/user_app_predictions.csv"
    )
    pd.testing.assert_frame_equal(user_app_predictions, predictions, check_dtype=False)

    # 5. ... and gives exactly the same results as the inference pipeline run with
    # kedro on the artifacts of the training: training and inference are in sync
    run(project_path, "inference")
    kedro_predictions = pd.read_csv(
        project_path / "data/07_model_output/predictions.csv"
    )
    pd.testing.assert_frame_equal(kedro_predictions, user_app_predictions)
