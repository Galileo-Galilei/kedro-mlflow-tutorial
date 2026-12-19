# kedro mlflow tutorial

## Introduction

### Pre-requisite

This tutorial assumes the user is familiar with Kedro, and in particular with its [spaceflights tutorial](https://docs.kedro.org/en/stable/tutorials/spaceflights_tutorial/), which this project starts from. It uses a `kedro>=0.19, <0.20` project template.

> [!IMPORTANT]
> This branch is **frozen** for `kedro>=0.19.0, <0.20.0`: it only receives fixes to stay installable. The tutorial for the latest Kedro version lives on the [`main`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/tree/main) branch.

There is one branch per Kedro version, each with a working tutorial:

| Branch | Kedro | kedro-mlflow | mlflow | Python |
|---|---|---|---|---|
| [`main`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/tree/main) | `>=1.0, <2.0` | `>=3.0, <4.0` | `3.x` | `>=3.11` |
| [`main-kedro-0.19`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/tree/main-kedro-0.19) (this branch) | `>=0.19, <0.20` | `0.14.x` | `2.x` | `3.11` |
| [`main-kedro-0.18`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/tree/main-kedro-0.18) | `>=0.18, <0.19` | `0.11.x` | `1.26.1` | `3.9` |
| [`main-kedro-0.17`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/tree/main-kedro-0.17) | `0.17.7` | `0.8.1` | `1.26.1` | `3.8` |
| [`main-kedro-0.16`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/tree/main-kedro-0.16) | `0.16.6` | `0.4.1` | `1.26.1` | `3.8` |

The branches for `kedro<0.19` use a different dataset (IMDB movie reviews) to show the same concepts.

### Goal of the tutorial

This tutorial shows how to use the [kedro-mlflow plugin](https://github.com/Galileo-Galilei/kedro-mlflow) as a mlops framework.

Specifically, it focuses on how one can use `pipeline_ml_factory` to maintain consistency between training and inference and prepare deployment. It shows best practices on code organization to ensure an easy transition to deployment and strong reproducibility.

It does not emphasize the [experiment tracking capabilities of `kedro-mlflow`](https://kedro-mlflow.readthedocs.io/en/stable/source/03_experiment_tracking/index.html), including automatic parameters tracking: have a look at the documentation to see what it is capable of!

### Disclaimer

**This is NOT a Kaggle competition. I will not try to create the best model (nor even a _good_ model)** to solve this problem. This should not be considered as data science best practices on how to train a model. Each pipeline node has a specific educational purpose to explain one use case `kedro-mlflow` can handle.

### Installation

1. Clone the repo:

```bash
git clone https://github.com/Galileo-Galilei/kedro-mlflow-tutorial
cd kedro-mlflow-tutorial
```

2. Install the project in a virtual environment, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
uv pip install -e .
```

or with `pip`:

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -e .
```

_Note: You don't need to call the `kedro mlflow init` command as you do in a freshly created project, since the [`mlflow.yml`](conf/base/mlflow.yml) is already configured. By default, the runs are stored in a `mlruns` folder at the root of the project._

_Note: this branch is tested with Python 3.11. Its dependencies have upper bounds so that it keeps working when new major versions are released._

## Project components

### Introducing the task and dataset

We use the data of the Kedro spaceflights tutorial, which comes with the project (in [`data/01_raw`](data/01_raw)):

- `shuttles.xlsx`: the characteristics of ~15,000 space shuttles (type, engines, capacity, cancellation policy...) and the **price** of a trip,
- `companies.csv`: the companies which own the shuttles (rating, location, IATA approval...),
- `reviews.csv`: the reviews of each shuttle (scores, number of reviews...).

We train a model to **predict the price of a shuttle** from its characteristics, its company and its reviews.

### From the spaceflights starter to this tutorial

This branch is a backport to kedro 0.19 of the [`main`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/tree/main) branch, which was created with:

```bash
kedro new --starter spaceflights-pandas --name "kedro mlflow tutorial"
```

and whose [first commit](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial/commits/main) is the raw starter. The starter is not usable as is to deploy a model, because it cleans each raw table *before* joining them: the end user of the model sends raw data, so the cleaning must be part of the inference pipeline. The tutorial makes the following changes:

1. the `data_processing` pipeline becomes the `etl_app`: it only joins the raw tables, and separates what the user will send (the `instances`) from what only exists for past data (the `labels`),
2. the `data_science` pipeline becomes the `ml_app`: the cleaning moves there, and it gets an object fitted on data, a resource shared between training and inference, and some post processing of the predictions. Each node is tagged `training`, `inference` or both,
3. the training and inference pipelines are bound with `pipeline_ml_factory`, and the metrics and plots are logged in mlflow through the catalog,
4. a `user_app` shows how to consume the model,
5. the `reporting` pipeline of the starter is removed, since it is not related to the model.

### Folder architecture

The project is divided into 3 applications (i.e. subfolders in [`src/kedro_mlflow_tutorial/pipelines`](src/kedro_mlflow_tutorial/pipelines)). The reasons for such a division are detailed in [kedro-mlflow's documentation](https://kedro-mlflow.readthedocs.io/en/stable/source/04_pipeline_as_model/02_framework_ml/02_ml_project_components.html):

- `etl_app`: This app contains 2 pipelines:
  - `etl_instances`: this pipeline creates the `instances` dataset, which is the input of the ml app. The `instances` dataset represents the raw data any user of your ml pipeline will send you. In practice this is a business object (here, the description of a shuttle), not something that requires heavy preprocessing from your user.
  - `etl_labels`: this pipeline creates the `labels` dataset (the price of the shuttles), which is another input of the ml app since our task is supervised. It must be a different pipeline from the one which creates the instances because when you deploy your model, the labels will not be available!
- `ml_app`: This app contains 2 pipelines:
  - `training`: this pipeline trains and persists your machine learning model as well as any necessary artifacts (here, a preprocessor) which will be reused by inference.
  - `inference`: this pipeline is the one you will deploy to your end user. It takes `instances` and returns `predictions`.
  - it is possible to add many other pipelines, e.g. `monitoring` (takes `instances` and returns stats on predictions), `evaluation` (takes `instances` and `labels` and returns updated model metrics), `explanation` (takes instances and returns model explanations like shap values...). We do not add such pipelines to keep the example simple.
- `user_app`: This application is composed of as many pipelines as you have use cases for your model. In this example, we stick to a single pipeline:
  - `user_app`: this pipeline takes a mlflow model (the entire inference pipeline) and the instances, and performs all the business logic.

> For the sake of simplicity and educational purpose, we keep the etl and user_app pipelines very simple and focus on the ml pipelines. In real life, etl and user_app may be very complex.

### Create the instances and labels datasets

To create the `instances` and `labels` datasets, run the [etl pipelines](src/kedro_mlflow_tutorial/pipelines/etl_app/pipeline.py):

```bash
kedro run --pipeline=etl_instances
kedro run --pipeline=etl_labels
```

Since they are [persisted in the `catalog.yml` file](conf/base/catalog.yml), you will be able to reuse them afterwards.

_Note: there is nothing to track in mlflow when running the etl pipelines, so they are listed in `tracking.disable_tracking.pipelines` in [`mlflow.yml`](conf/base/mlflow.yml)._

## Pipeline packaging and autologging

### Bind your training and inference pipelines declaratively

The key part is to convert your `training` pipeline from a `Pipeline` kedro object to a [`PipelineML` kedro-mlflow object](https://kedro-mlflow.readthedocs.io/en/stable/source/04_pipeline_as_model/01_pipeline_as_custom_model/02_scikit_learn_like_pipeline.html).

This is done in the [`pipeline_registry.py`](src/kedro_mlflow_tutorial/pipeline_registry.py) file with the `pipeline_ml_factory` helper function:

```python
from kedro_mlflow.pipeline import pipeline_ml_factory

from kedro_mlflow_tutorial.pipelines import etl_app, ml_app, user_app

INFERENCE_REQUIREMENTS = ["kedro", "kedro-datasets", "kedro-mlflow", "pandas", "scikit-learn"]


def register_pipelines() -> dict[str, Pipeline]:
    ...
    ml_pipeline = ml_app.create_pipeline()
    inference_pipeline = ml_pipeline.only_nodes_with_tags("inference")

    training_pipeline = pipeline_ml_factory(
        training=ml_pipeline.only_nodes_with_tags("training"),
        inference=inference_pipeline,
        input_name="instances",
        log_model_kwargs={
            "artifact_path": "shuttle_price_model",
            "signature": "auto",
            "code_paths": [str(Path(__file__).parent)],
            "pip_requirements": [f"{lib}=={version(lib)}" for lib in INFERENCE_REQUIREMENTS],
        },
    )

    return {
        "training": training_pipeline,
        "inference": inference_pipeline,
        ...
    }
```

Let's break it down:

- we already have `training` and `inference` pipelines written in pure kedro, which are filtered from a bigger pipeline with their tags.
- we "bind" these two pipelines with the `pipeline_ml_factory` function with the following arguments:
  - `training`: the pipeline that will be executed when launching the `kedro run --pipeline=training` command.
  - `inference`: the pipeline which will be logged in mlflow as a [mlflow model](https://mlflow.org/docs/latest/ml/model/) at the end of the training pipeline.
  - `input_name`: the name in the `catalog.yml` of the dataset which contains the data the model will receive (here, `instances`). It must be an input of the inference pipeline.
  - `kpm_kwargs` (optional, not used here): options of the `KedroPipelineModel` which wraps the inference pipeline, e.g. the kedro `runner` to use or the `copy_mode` of the datasets.
  - `log_model_kwargs` (optional): any argument you want to pass to [`mlflow.pyfunc.log_model()`](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html#mlflow.pyfunc.log_model), e.g.:
    - `artifact_path`: the name of the folder of the model in the artifacts of the run.
    - `signature`: the [mlflow signature](https://mlflow.org/docs/latest/ml/model/signatures/) of the model: the columns and types of the `instances`, and the parameters of the inference pipeline. If you set it to `"auto"`, `kedro-mlflow` infers it from the training data. It is used to check the data sent to the model when predicting.
    - `code_paths` and `pip_requirements`: the inference pipeline calls the functions of this project. `code_paths` ships the code of the project with the model, and `pip_requirements` lists the libraries needed to predict, pinned to the versions used for training. This way, the model can be served in a fresh environment where this project is not installed (see [scenario 3](#scenario-3-serve-the-model-with-mlflow)).

### Create your ml application

The ml application (which contains both the `training` and `inference` pipelines) can be created step by step. The goal is to tag each node as either `["training"]`, `["inference"]` or `["training", "inference"]` in [`ml_app/pipeline.py`](src/kedro_mlflow_tutorial/pipelines/ml_app/pipeline.py). This enables sharing nodes and ensures consistency between the two pipelines. All the functions are in [`ml_app/nodes.py`](src/kedro_mlflow_tutorial/pipelines/ml_app/nodes.py), grouped by use case.

You can encounter the following use cases:

1. a **preprocessing node which performs deterministic operations with no parameters**: `clean_instances` converts the raw strings (`"t"`/`"f"`, `"95%"`) to booleans and numbers. Tag these nodes as `["training", "inference"]` to ensure they are used in both pipelines.

2. a **preprocessing node which performs deterministic operations with a resource shared** between training and inference: `encode_cancellation_policy` converts the cancellation policy to how restrictive it is, with a mapping that comes from business knowledge and is stored in a file. Tag such nodes as `["training", "inference"]`, and persist the shared resource in the `catalog.yml`:

    ```yaml
    # catalog.yml

    cancellation_policy_mapping:
      type: yaml.YAMLDataset  # <- This must be any Kedro Dataset other than "MemoryDataset"
      filepath: data/01_raw/cancellation_policy_mapping.yml  # <- This must be a local path, no matter what your mlflow storage is (S3 or other)
    ```

3. a **preprocessing node which produces an object fitted on data**, which is reused to apply the processing to new data. Some examples are a tokenizer, an encoder, a vectorizer, and obviously the machine learning model itself... Such operations must absolutely be split in two different nodes:
    - a `fit_preprocessor` node which creates the object (here, a scikit-learn `ColumnTransformer` which fills the missing values with the median of the training data and one hot encodes the categorical features). It is tagged as `["training"]` only because the object must not be refitted on new data. This object must be persisted in the `catalog.yml` for further reuse:

    ```yaml
    # catalog.yml

    preprocessor:
      type: pickle.PickleDataset  # <- This must be any Kedro Dataset other than "MemoryDataset"
      filepath: data/06_models/preprocessor.pkl  # <- This must be a local path, no matter what your mlflow storage is (S3 or other)
    ```

    - an `apply_preprocessor` node which applies the object to the data. It is tagged as `["training", "inference"]` because it needs to be applied in both pipelines.

    _Note: the one hot encoder is created with `handle_unknown="ignore"`: a category which did not exist at training time (e.g. a new shuttle type) does not make the prediction fail._

4. some **training specific operations** (parse the price and take its logarithm, split between train and test datasets, train the model...) which are tagged as `["training"]` only.

5. some **post analysis after model training** to assess its performance. Since they are not used in inference, tag these nodes as `["training"]`. You can log them in mlflow through the `catalog.yml` to make comparisons between runs easier:

    ```yaml
    # catalog.yml

    # the loss at each iteration of the training, logged as a metric history
    train_loss:
      type: kedro_mlflow.io.metrics.MlflowMetricHistoryDataset

    validation_loss:
      type: kedro_mlflow.io.metrics.MlflowMetricHistoryDataset

    # a dict of metrics: r2_score, mae, max_error
    metrics:
      type: kedro_mlflow.io.metrics.MlflowMetricsHistoryDataset

    # a matplotlib figure, saved locally and logged as an artifact of the run
    feature_importance:
      type: kedro_mlflow.io.artifacts.MlflowArtifactDataset
      dataset:
        type: matplotlib.MatplotlibDataset
        filepath: data/08_reporting/feature_importance.png
    ```

6. some **post processing of the predictions** for better rendering. The model predicts the logarithm of the price: `format_predictions` converts it back to dollars, rounds it, and identifies each prediction with the `id` of the shuttle. It is tagged as `["inference"]`. The number of decimals is a parameter of the inference pipeline (`params:price_rounding` in [`parameters_ml_app.yml`](conf/base/parameters_ml_app.yml)): it can be changed by the user of the model when predicting (see [below](#change-the-parameters-of-the-inference-pipeline-at-prediction-time)).

### See autologging in action

Once you have declared your training pipeline as a `PipelineML` object, the associated inference pipeline is logged automatically at the end of the execution along with:

- all the persisted objects which are inputs of your inference pipeline (the preprocessor, the model, the cancellation policy mapping) as mlflow artifacts,
- the requirements and the code needed to predict,
- the signature of the model,
- your inference pipeline as a python object.

1. Run the pipeline:

```bash
kedro run --pipeline=training
```

2. Open the UI:

```bash
kedro mlflow ui
```

and open <http://127.0.0.1:5000> in your browser.

3. Open the `kedro_mlflow_tutorial` experiment, and the last `training` run:

- the parameters of the training pipeline have been automatically recorded,
- the metrics contain the `train_loss` and `validation_loss` curves (one point per iteration of the training) and the `metrics.r2_score`, `metrics.mae` and `metrics.max_error` metrics,
- the artifacts of the run contain the `feature_importance.png` plot.

4. The inference pipeline is logged as a mlflow model in the `shuttle_price_model` folder of the artifacts of the run. Note the **run id** (shown on the run page), which you will need to use the model. The folder contains:

- the `artifacts` folder with all the artifacts needed for inference which were produced by training (`preprocessor.pkl`, `regressor.pkl`, `cancellation_policy_mapping.yml`),
- the `code` folder, with the code of the project (declared with `code_paths`),
- the `MLmodel` file which contains mlflow metadata, including the model signature: the columns of `instances` as inputs, and `price_rounding` and `runner` as parameters,
- the `requirements.txt` and `python_env.yaml` files with the environment needed to predict,
- the `python_model.pkl` object which contains the inference pipeline.

> By following these simple steps (basically ~10 lines of code to declare our training and inference pipelines in `pipeline_registry.py` with `pipeline_ml_factory`), we have a **perfect synchronicity between our training and inference pipelines**. Each code change (adding a node or modifying a function), parameter change or data change (through artifacts fitting) is automatically resolved. **You are now sure that you will be able to predict from any old run** in one line of code!

## Serve the inference pipeline to an end user

In the examples below, replace `<run-id>` with the id of your training run, as shown in the mlflow UI. The model is referred to as `runs:/<run-id>/shuttle_price_model`.

### Scenario 1: Reuse from a python script

If anyone else wants to reuse your model from python, the `load_model` function of mlflow is what you need. Run this script from the root of the project:

```python
from pathlib import Path

from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from mlflow.pyfunc import load_model

PROJECT_PATH = Path.cwd()
MODEL_URI = "runs:/<run-id>/shuttle_price_model"

bootstrap_project(PROJECT_PATH)
with KedroSession.create(project_path=PROJECT_PATH) as session:
    context = session.load_context()  # kedro-mlflow configures mlflow here
    instances = context.catalog.load("instances")

model = load_model(MODEL_URI)
predictions = model.predict(instances)
```

The model takes the raw `instances` and returns a `pandas.DataFrame` with the `id` of each shuttle and its `predicted_price`.

### Scenario 2: Reuse in a kedro pipeline

Say that you want to reuse this trained model in a kedro pipeline, like the user_app. The easiest way to do it is to add the model in the [`catalog.yml`](conf/base/catalog.yml) file:

```yaml
pipeline_inference_model:
  type: kedro_mlflow.io.models.MlflowModelTrackingDataset
  flavor: mlflow.pyfunc
  pyfunc_workflow: python_model
  artifact_path: shuttle_price_model
  run_id: ${runtime_params:run_id,null}  # passed with "kedro run --params"
```

Then you can reuse it in a node to predict with this model, which is the entire inference pipeline at the time you launched the training. An example is [given in the user_app folder](src/kedro_mlflow_tutorial/pipelines/user_app/pipeline.py). To try it out:

```bash
kedro run --pipeline=user_app --params=run_id=<run-id>
```

The predictions are saved in `data/08_reporting/user_app_predictions.csv`. You can check that they are exactly the same as the ones of the inference pipeline run with kedro on the artifacts of the last training (`kedro run --pipeline=inference`, saved in `data/07_model_output/predictions.csv`). Enjoy modifying the `user_app` to add your own monitoring!

### Scenario 3: Serve the model with mlflow

The two previous scenarios assume that your end user uses python (or even more restrictive, kedro) to load the model and predict with it. For many applications, the real "user app" which consumes your pipeline is not written in python, and is not even aware of your code.

Fortunately, mlflow provides helpers to serve the model as an API with one line of code. Run it from the root of the project (where the `mlruns` folder is):

```bash
mlflow models serve -m "runs:/<run-id>/shuttle_price_model" --env-manager local --port 5001
```

With `--env-manager local`, the model is served in your current environment. Without it, mlflow creates a new environment from the requirements logged with the model (this requires [pyenv](https://github.com/pyenv/pyenv)), and the model is served with the code logged with it: this is how it would run on a server where this project is not installed.

You can test it with:

```bash
curl -X POST http://127.0.0.1:5001/invocations -H "Content-Type: application/json" -d '{
  "dataframe_records": [{
    "id": 1, "shuttle_location": "Niue", "shuttle_type": "Type F5", "engine_type": "Quantum",
    "engine_vendor": "ThetaBase Services", "engines": 1.0, "passenger_capacity": 2,
    "cancellation_policy": "strict", "crew": 1.0, "d_check_complete": "t",
    "moon_clearance_complete": "f", "company_id": 1, "review_scores_rating": 90.0,
    "review_scores_comfort": 9.0, "review_scores_amenities": 9.0, "review_scores_trip": 9.0,
    "review_scores_crew": 9.0, "review_scores_location": 9.0, "review_scores_price": 9.0,
    "number_of_reviews": 10, "reviews_per_month": 1.0, "company_rating": "95%",
    "company_location": "Niue", "total_fleet_count": 1.0, "iata_approved": "t"
  }]
}'
```

which returns `{"predictions": [{"id": 1, "predicted_price": ...}]}`. _On Windows, save the json body in a `request.json` file and use `-d @request.json`._

The most common way to deploy it is to dockerize it (see `mlflow models build-docker`), but this is beyond the scope of this tutorial. mlflow provides a lot of [documentation on deployment](https://mlflow.org/docs/latest/ml/deployment/) on different target platforms.

### Change the parameters of the inference pipeline at prediction time

Since `kedro-mlflow==0.14.0`, all the parameters of the inference pipeline (the `params:` inputs of its nodes) are part of the model signature, with the value used at training time as default. The user of the model can change them when predicting, without retraining. Here, the number of decimals of the predicted price:

- from python:

```python
model.predict(instances, params={"price_rounding": -2})  # round to the hundred
```

- with the API, in the body of the request:

```json
{"dataframe_records": [...], "params": {"price_rounding": 0}}
```

The special `runner` parameter changes the kedro runner used to run the inference pipeline, e.g. `params={"runner": "ThreadRunner"}`.
