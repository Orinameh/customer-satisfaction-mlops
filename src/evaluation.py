import logging
from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics import mean_squared_error, root_mean_squared_error, r2_score


class Evaluation(ABC):
    """
        Abstract class for model evaluation.
    """

    @abstractmethod
    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Evaluates the model on the test data.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
        """
        pass


class MSE(Evaluation):
    """
        Evaluation Strategy that uses the Mean Squared Error (MSE) metric.
    """

    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculates the Mean Squared Error (MSE) between true and predicted labels.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.

        Returns:
            float: Mean Squared Error score.
        """
        try:
            mse = mean_squared_error(y_true, y_pred)
            logging.info(f"Mean Squared Error calculated: {mse}")
            return mse
        except Exception as e:
            logging.error(f"Error calculating Mean Squared Error: {e}")
            raise e
        
    
class R2(Evaluation):
    """
      Evaluation Strategy that uses the R-squared (R2) metric.
    """

    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculates the R-squared (R2) score between true and predicted labels.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.

        Returns:
            float: R-squared score.
        """
        try:
            r2 = r2_score(y_true, y_pred)
            logging.info(f"R-squared calculated: {r2}")
            return r2
        except Exception as e:
            logging.error(f"Error calculating R-squared: {e}")
            raise e
        
class RMSE(Evaluation):
    """
      Evaluation Strategy that uses the Root Mean Squared Error (RMSE) metric.
    """

    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculates the Root Mean Squared Error (RMSE) between true and predicted labels.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.

        Returns:
            float: Root Mean Squared Error score.
        """
        try:
            rmse = root_mean_squared_error(y_true, y_pred)
            logging.info(f"Root Mean Squared Error calculated: {rmse}")
            return rmse
        except Exception as e:
            logging.error(f"Error calculating Root Mean Squared Error: {e}")
            raise e