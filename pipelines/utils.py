import logging
import pandas as pd

from src.data_cleaning import DataCleaning, DataPreProcessStrategy

def get_data_for_test() -> str:
    try:
        df = pd.read_csv(
        "/Users/david-evhade/Documents/projects/customer-satisfaction-mlops/data/olist_customers_dataset.csv"
        )
        df = df.sample(n=100)
        preprocess_strategy = DataPreProcessStrategy()
        data_cleaner = DataCleaning(df, preprocess_strategy)
        cleaned_df = data_cleaner.handle_data()
        cleaned_df.drop(["review_score"], axis=1, inplace=True)
        result = cleaned_df.to_json(orient="split")
        return result
    except Exception as e:
        logging.error(f"Error in get_data_for_test: {e}")
        raise e