import subprocess
import os
import mlflow

from typing import cast

from pipelines.deployment_pipeline import continuous_deployment_pipeline, inference_pipeline
import click
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
from zenml.integrations.mlflow.services.mlflow_deployment import MLFlowDeploymentService

# Set MLflow tracking URI - must be done BEFORE any MLflow operations
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_TRACKING_URI
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


# Patch subprocess to use 'uv pip' instead of 'pip' for ZenML compatibility
_original_check_output = subprocess.check_output

def patched_check_output(args, *a, **kwargs):
    if isinstance(args, list) and args[0] == "pip":
        args = ["uv", "pip"] + args[1:]
    return _original_check_output(args, *a, **kwargs)

subprocess.check_output = patched_check_output

DEPLOY = "deploy"
PREDICT = "predict"
DEPLOY_AND_PREDICT = "deploy_and_predict"

# create experiment if not exists
def setup_mlflow_experiment(experiment_name: str = "continuous_deployment_pipeline"):
    """Create MLflow experiment if it doesn't exist."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
        print(f"Created MLflow experiment: {experiment_name} (ID: {experiment_id})")
    else:
        print(f"Using existing MLflow experiment: {experiment_name} (ID: {experiment.experiment_id})")
    
    mlflow.set_experiment(experiment_name)



@click.command()
@click.option(
    "--config",
    "-c",
    type=click.Choice([DEPLOY, PREDICT, DEPLOY_AND_PREDICT]),
    default=DEPLOY_AND_PREDICT,
    help="Optionally, you can choose to only run deployment "
    "pipeline, to train and deploy a model (`deploy`), or to "
    "only run a prediction against the deployed model (`predict`). "
    "By default, both pipelines will be run (`deploy_and_predict`).",
)
@click.option(
    "--min-accuracy",
    default=0,
    help="Minimum accuracy required to deploy the model",
)
def run_deployment(config: str, min_accuracy: float):

    # Setup MLflow experiment
    setup_mlflow_experiment("continuous_deployment_pipeline")

    mlflow_model_deployer_component = MLFlowModelDeployer.get_active_model_deployer()
    if config in [DEPLOY, DEPLOY_AND_PREDICT]:
        print("Running deployment pipeline...")
        continuous_deployment_pipeline(
            data_path="/Users/david-evhade/Documents/projects/customer-satisfaction-mlops/data/olist_customers_dataset.csv",
            min_accuracy=min_accuracy,
            workers=3,
            timeout=60,
        )

    if config in [PREDICT, DEPLOY_AND_PREDICT]:
        print("Running inference pipeline...")
        inference_pipeline(
            pipeline_name="continuous_deployment_pipeline",
            pipeline_step_name="mlflow_model_deployer_step",
        )

    print(
        "\n[bold]You can inspect your experiment runs with:[/bold]\n"
        f"[italic green]mlflow ui --backend-store-uri {MLFLOW_TRACKING_URI}[/italic green]\n"
        "\nYour runs are tracked within the `train_pipeline` pipeline."
    )

    # Fetch existing services with same pipeline
    existing_services = mlflow_model_deployer_component.find_model_server(
        pipeline_name="continuous_deployment_pipeline",
        pipeline_step_name="mlflow_model_deployer_step",
        model_name="model",
    )

    if existing_services:
        service = cast(MLFlowDeploymentService, existing_services[0])

        if service.is_running:
            print(
                f"MLflow model deployment service is running locally as a daemon "
                "process service and accepts inference requests at:\n"
                f"  {service.prediction_url}\n"
                f"To stop the service, run "
                f"[italic green]`zenml model-deployer delete "
                f"{str(service.uuid)}`[/italic green]"
            )
        elif service.is_failed:
            print(
                f"MLflow model deployment service is in a failed state:\n"
                f" Last state: '{service.status.state.value}'\n"
                f" Last error: '{service.status.last_error}'"
            )
        else:
            print(
                "No MLflow model deployment service is currently running. "
                "The deployment pipeline must be run to train a model and deploy it. "
                "Execute the same command with the `--deploy` flag to do so."
            )


if __name__ == "__main__":
    run_deployment()
