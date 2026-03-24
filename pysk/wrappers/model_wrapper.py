from abc import ABC, abstractmethod

class ModelWrapper(ABC):
    def __init__(self, model):
        self.model = model

    def fit(self):
        pass

    def predict(self):
        pass

    def evaluate(self, x, y):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass