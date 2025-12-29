import json
import numpy as np
import pandas as pd
from zenml import Model, pipeline, step

# from zenml.config import DockerSettings
from zenml.constants import DEFAULT_SERVICE_START_STOP_TIMEOUT
from zenml.integrations.constants import MLFLOW

from zenml.integrations.mlflow.steps.mlflow_deployer import mlflow_model_deployer_step
from pydantic import BaseModel
from typing import Annotated, cast
from zenml.integrations.mlflow.flavors.mlflow_experiment_tracker_flavor import (
    MLFlowExperimentTrackerConfig,
)
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
from zenml.integrations.mlflow.services.mlflow_deployment import MLFlowDeploymentService

from .utils import get_data_for_test
from steps.clean_data import clean_data
from steps.config import ModelNameConfig
from steps.evaluation import evaluate_model
from steps.ingest_data import ingest_data
from steps.model_train import train_model

# docker_settings = DockerSettings(required_integrations=[MLFLOW])

# Configure MLflow settings for the pipeline
# mlflow_settings = MLFlowExperimentTrackerConfig(
#     nested=True,
#     tags={
#         "project": "experiment_tracker_for_deployment_pipeline",
#         "environment": "development",
#     },
#     experiment_name="continuous_deployment_pipeline",
#     tracking_uri="sqlite:///mlflow.db",
#     databricks_host=None,
#     tracking_insecure_tls=False,
#     enable_unity_catalog=False,
# )

model_ = Model(
    name="customer_satisfaction_model",
)


class DeploymentTriggerConfig(BaseModel):
    """Configuration for the deployment trigger."""

    min_accuracy: float = 0
    workers: int = 1
    timeout: int = DEFAULT_SERVICE_START_STOP_TIMEOUT


@step(enable_cache=False)
def dynamic_importer() -> str:
    """Dynamically imports the MLflow deployment service.

    Returns:
        str: The name of the pipeline that deployed the MLflow prediction server.
    """
    data = get_data_for_test()

    return data


@step
def deployment_trigger(
    r2: Annotated[float, "r2"],
    config: DeploymentTriggerConfig,
) -> bool:
    """Decides whether to deploy the model based on its R2 score.

    Args:
        r2 (float): The R2 score of the evaluated model.
        config (DeploymentTriggerConfig): Configuration for deployment trigger.

    Returns:
        bool: True if the model should be deployed, False otherwise.
    """
    print(f"Model R2 Score: {r2}")
    print(f"Minimum Required Accuracy for Deployment: {config.min_accuracy}")
    return r2 >= config.min_accuracy


class MLFlowDeploymentLoaderStepParameters(BaseModel):

    pipeline_name: str
    step_name: str
    running: bool = True


@step(enable_cache=False)
def prediction_service_loader(
    pipeline_name: str,
    pipeline_step_name: str,
    running: bool = True,
    model_name: str = "model",
) -> MLFlowDeploymentService:
    """Get the prediction service started by the deployment pipeline.

    Args:
        pipeline_name (str): Name of the pipeline that deployed the MLflow prediction server.
        pipeline_step_name (str): Name of the step that deployed the MLflow prediction server.
        running (bool): Whether to return a running service or not.
        model_name (str): Name of the model that is deployed.

    Returns:
        MLFlowDeploymentService: The MLflow prediction server.
    """
    # Get the MLflow model deployer stack component
    model_deployer = MLFlowModelDeployer.get_active_model_deployer()
    # Fetch existing services with same pipeline name, step name and model name
    existing_services = model_deployer.find_model_server(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        model_name=model_name,
        running=running,
    )

    if not existing_services:
        raise RuntimeError(
            f"No MLflow prediction service deployed by the "
            f"{pipeline_step_name} step in the {pipeline_name} "
            f"pipeline for the '{model_name}' model is currently "
            f"running."
        )

    return cast(MLFlowDeploymentService, existing_services[0])


@step(model=model_)
def predictor(
    service: MLFlowDeploymentService,
    input_data: str,
) -> np.ndarray:
    """Make a prediction using the deployed MLflow model.

    Args:
        service (MLFlowDeploymentService): The MLflow prediction service.
        input_data (dict): The input data for prediction.

    Returns:
        dict: The prediction results.
    """
    service.start(timeout=30)
    data = json.loads(input_data)
    data.pop("columns")
    data.pop("index")
    columns_for_df = [
        "payment_sequential",
        "payment_installments",
        "payment_value",
        "price",
        "freight_value",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]
    df = pd.DataFrame(data["data"], columns=columns_for_df)
    json_list = json.loads(json.dumps(list(df.T.to_dict().values())))
    data = np.array(json_list)
    
    predictions = service.predict(data)
    print(f"Predictions: {predictions}")
    return predictions


# @pipeline(enable_cache=True, settings={"docker": docker_settings})
@pipeline(enable_cache=False, model=model_)
def continuous_deployment_pipeline(
    data_path: str,
    min_accuracy: float = 0,
    workers: int = 1,
    timeout: int = DEFAULT_SERVICE_START_STOP_TIMEOUT,
):
    """A pipeline that deploys a model if it meets the minimum accuracy requirement."""
    # Ingest data
    raw_data = ingest_data(data_path)

    config = ModelNameConfig(model_name="linear_regression")

    # Clean data
    X_train, X_test, y_train, y_test = clean_data(raw_data)

    # Train model
    model = train_model(X_train, X_test, y_train, y_test, config)

    # Evaluate model
    mse, r2, rmse = evaluate_model(model, X_test, y_test)

    print(f"Evaluated Model R2 Score: {r2}")
    print(f"MSE: {mse}")
    print(f"RMSE: {rmse}")

    deployment_decision = deployment_trigger(
        r2,
        DeploymentTriggerConfig(
            min_accuracy=min_accuracy, workers=workers, timeout=timeout
        ),
    )

    mlflow_model_deployer_step(
        model=model,
        deploy_decision=True,
        workers=workers,
        timeout=timeout,
    )


@pipeline(enable_cache=False, model=model_)
def inference_pipeline(pipeline_name: str, pipeline_step_name: str):
    """Run an inference pipeline with a given name and step name."""
    data = dynamic_importer()
    service = prediction_service_loader(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        model_name="model",
        running=False,
    )
    prediction = predictor(service=service, input_data=data)
    return prediction
