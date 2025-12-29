import logging
import pandas as pd
from zenml import step

from src.data_cleaning import DataCleaning, DataDivideStrategy, DataPreProcessStrategy
from typing import Tuple


@step
def clean_data(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Cleans the data and divides it into train and test
    
    argument -- 
        data: pd.DataFrame
            The input data to be cleaned.

    returns --
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,   
    """
    
    try:
        process_strategy = DataPreProcessStrategy()
        data_cleaning = DataCleaning(data, process_strategy)
        processed_data = data_cleaning.handle_data()

        divide_strategy = DataDivideStrategy()
        data_cleaning = DataCleaning(pd.DataFrame(processed_data), divide_strategy)
        X_train, X_test, y_train, y_test = data_cleaning.handle_data()
        logging.info(f"Data cleaned successfully.")
        return X_train, X_test, y_train, y_test
    except Exception as e:
        logging.error(f"Error cleaning data: {e}")
        raise e
