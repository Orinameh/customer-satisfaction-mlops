import logging
from abc import ABC, abstractmethod
from typing import Any

from sklearn.linear_model import LinearRegression


class Model(ABC):
    """
    Abstract class for all models.
    """

    @abstractmethod
    def train(self, X_train, y_train) -> Any:
        """
        Trains the model on given data.

        Args:
            X_train: Training data
            y_train: Target data
        """
        pass

class LinearRegressionModel(Model):
    """
    Linear Regression model implementation.
    """

    def train(self, X_train, y_train, **kwargs) :
        """
        Trains the Linear Regression model.

        Args:
            X_train: Training data
            y_train: Target data
        """
        try:
            model = LinearRegression(**kwargs)
            model.fit(X_train, y_train)
            logging.info("Model trained successfully.")
            return model
        except Exception as e:
            logging.error(f"Error training model: {e}")
            raise e
    