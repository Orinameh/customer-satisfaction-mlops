import logging
from abc import ABC, abstractmethod
from typing import Tuple, Union, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split



class DataStrategy(ABC):
    """
    Abstract class defining the strategy for handling data.
    """

    @abstractmethod
    def handle_data(self, data: pd.DataFrame) -> Any:
        pass


class DataPreProcessStrategy(DataStrategy):
    """
    Strategy for preprocessing data.
    """

    def handle_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess data.

        Args:
            data: Input data.

        Returns:
            pd.DataFrame: Preprocessed data.
        """
        try:

            data = data.drop(
                [
                    "order_approved_at",
                    "order_delivered_carrier_date",
                    "order_delivered_customer_date",
                    "order_estimated_delivery_date",
                    "order_purchase_timestamp",
                ],
                axis=1,
            )

            data["product_weight_g"] = data["product_weight_g"].fillna(
                data["product_weight_g"].median()
            )
            data["product_length_cm"] = data["product_length_cm"].fillna(
                data["product_length_cm"].median()
            )
            data["product_height_cm"] = data["product_height_cm"].fillna(
                data["product_height_cm"].median()
            )
            data["product_width_cm"] = data["product_width_cm"].fillna(
                data["product_width_cm"].median()
            )
            data["review_comment_message"] = data["review_comment_message"].fillna("No review")

            data = data.select_dtypes(include=[np.number])

            cols_to_drop = ["customer_zip_code_prefix", "order_item_id"]
            data = data.drop(cols_to_drop, axis=1)

            return data
        except Exception as e:
            logging.error(f"Error in preprocessing data: {e}")
            raise e


class DataDivideStrategy(DataStrategy):
    """
    Strategy for dividing data into features and target.
    """

    def handle_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Divide data into train and test.

        Args:
            data: Input data.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]: X_train, X_test, y_train, y_test.
        """
        try:
            X = data.drop("review_score", axis=1)
            y = data["review_score"]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            return X_train, X_test, y_train, y_test        
        except Exception as e:
            logging.error(f"Error in dividing data: {e}")
            raise e
        
class DataCleaning:
    """
    Class to handle data cleaning operations.
    """

    def __init__(self, data: pd.DataFrame, strategy: DataStrategy):
        """
        Instantiates the DataCleaning class.

        Args:
            data: Input data.
            strategy: Strategy for handling data.
        """
        self.data = data
        self.strategy = strategy

    def handle_data(self) -> Any:
        """
        Handle data based on the provided strategy.

        Returns:
            Any: Processed data (DataFrame, Series, or Tuple depending on strategy).
        """
        try:
            return self.strategy.handle_data(self.data)
        except Exception as e:
            logging.error(f"Error in handling data: {e}")
            raise e
    
