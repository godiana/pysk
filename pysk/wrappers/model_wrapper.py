from abc import ABC, abstractmethod

from ml_fight.anomaly.oop.wrappers.data import Data

class ModelWrapper(ABC):
    def __init__(self, model):
        """
        Initialize the ModelWrapper.

        Args:
            model: Can be a PyTorch model or a scikit-learn model.
        """
        self.model = model

    def fit(self, data: Data):
        pass

    def predict(self, data: Data):
        pass

    def evaluate(self, data: Data):
        pass