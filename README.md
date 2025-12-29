
### Customer Satisfaction MLOps Project

#### The project is designed to predict customer satisfaction using machine learning and MLOps principles. It leverages ZenML for pipeline orchestration, MLflow for experiment tracking, and scikit-learn for model training. The project follows a structured approach to data cleaning, preprocessing, model training, and evaluation, ensuring reproducibility and maintainability.

##### Project Structure

The project is organized as follows:

```
customer-satisfaction-mlops/
│   ├── .gitignore
│   ├── pyproject.toml
│   ├── README.md
│   ├── run_pipeline.py
    |-- run_deployment.py
│   ├── pipelines/
    |   ├── deployment_pipeline.py
│   │   └── training_pipeline.py
│   ├── data/
│   ├── src/
│   │   ├── data_cleaning.py
│   │   ├── evaluation.py
│   │   ├── model_dev.py
│   └── steps/
│       ├── clean_data.py
        ├── config.py
│       ├── evaluate.py
│       ├── ingest_data.py
│       └── model_train.py

        

```

### Installation

To set up the project, follow these steps:

1. Clone the repository:
   ```bash
   git clone https://github.com/orinameh/customer-satisfaction-mlops.git
   cd customer-satisfaction-mlops
   ```

2. Create a virtual environment and activate it:
   ```bash
   uv init
   uv venv
   source .venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. Install the dependencies:
   ```bash
   uv sync
   ```

### Usage

To run the pipeline, execute the following command:
```bash
uv run run_pipeline.py
```

### Acknowledgement

Thanks to [FreeCodeCamp](https://www.youtube.com/watch?v=-dJPoLm_gtE&t=88s) for an inspiring tutorial
