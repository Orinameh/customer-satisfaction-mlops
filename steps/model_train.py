import logging
import pandas as pd
from sklearn.linear_model import LinearRegression
from zenml import step
from zenml.client import Client
from zenml.experiment_trackers.base_experiment_tracker import BaseExperimentTracker
import mlflow

from src.model_dev import LinearRegressionModel
from .config import ModelNameConfig

experiment_tracker = Client().active_stack.experiment_tracker

@step(experiment_tracker=experiment_tracker.name if isinstance(experiment_tracker, BaseExperimentTracker) else "mlflow_tracker")
def train_model(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: ModelNameConfig,
) -> LinearRegression:
    """
    Trains a machine learning model on the ingested data.

    Args:
        X_train (pd.DataFrame): Input data for model training.
        X_test (pd.DataFrame): Input data for model testing.
        y_train (pd.Series): Target data for model training.
        y_test (pd.Series): Target data for model testing.
        config: Model configuration.

    Returns:
        LinearRegression: Trained model.
    """
    
    try:
        model = None

        if config.model_name == "linear_regression":
            # Use MLflow if experiment tracker is available
            mlflow.autolog()
            model = LinearRegressionModel()
            trained_model = model.train(X_train, y_train)
            return trained_model

        else:
            raise ValueError(f"Unknown model name: {config.model_name}")
    except Exception as e:
        logging.error(f"Error in training model: {e}")
        raise e
