import logging
from typing import Annotated, Tuple
import pandas as pd
from sklearn.linear_model import LinearRegression
from zenml import step
from zenml.client import Client
import mlflow
from zenml.experiment_trackers.base_experiment_tracker import BaseExperimentTracker

from src.evaluation import MSE, R2, RMSE

experiment_tracker = Client().active_stack.experiment_tracker

@step(experiment_tracker=experiment_tracker.name if isinstance(experiment_tracker, BaseExperimentTracker) else "mlflow_tracker")
def evaluate_model(
    model: LinearRegression, X_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Annotated[float, "mse"], Annotated[float, "r2"], Annotated[float, "rmse"]]:
    """
    Evaluates the trained machine learning model.

    Args:
        model (RegressorMixin): Trained model.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test labels.

    Returns:
        Tuple[float, float, float]: MSE, R2, and RMSE scores
    """
    try:
        logging.info("Evaluating the model on test data.")
        y_pred = model.predict(X_test)

        mse = MSE().calculate_score(y_test.to_numpy(), y_pred)
        mlflow.log_metric("mse", mse)

        r2 = R2().calculate_score(y_test.to_numpy(), y_pred)
        mlflow.log_metric("r2", r2)
        
        rmse = RMSE().calculate_score(y_test.to_numpy(), y_pred)
        mlflow.log_metric("rmse", rmse)

        logging.info(f"MSE: {mse}, R2: {r2}, RMSE: {rmse}")

        return mse, r2, rmse
    except Exception as e:
        logging.error(f"Error evaluating model: {e}")
        raise e
