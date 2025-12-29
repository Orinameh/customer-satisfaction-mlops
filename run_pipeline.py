import subprocess

from pipelines.training_pipeline import train_pipeline

# Patch subprocess to use 'uv pip' instead of 'pip' for ZenML compatibility
_original_check_output = subprocess.check_output

def patched_check_output(args, *a, **kwargs):
    if isinstance(args, list) and args[0] == "pip":
        args = ["uv", "pip"] + args[1:]
    return _original_check_output(args, *a, **kwargs)

subprocess.check_output = patched_check_output

if __name__ == "__main__":
    data_path = "/Users/david-evhade/Documents/projects/customer-satisfaction-mlops/data/olist_customers_dataset.csv"
    train_pipeline(data_path=data_path)