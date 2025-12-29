from pydantic import BaseModel

class ModelNameConfig(BaseModel):
    """
    Configuration class for specifying the model name.
    """
    
    model_name: str = "linear_regression"