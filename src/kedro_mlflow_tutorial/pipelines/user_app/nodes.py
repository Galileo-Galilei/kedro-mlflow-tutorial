import pandas as pd
from mlflow.pyfunc import PyFuncModel


def predict_with_mlflow(model: PyFuncModel, instances: pd.DataFrame) -> pd.DataFrame:
    """The model is the whole inference pipeline: it takes the raw instances and
    returns the formatted predictions. The business logic of the application
    (monitoring, alerting, reporting...) would come next."""
    return model.predict(instances)
