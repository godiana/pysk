from model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.wrappers import ModelWrapper

class SklearnWrapper(ModelWrapper):
    def __init__(self, model, metrics):
        super().__init__(model)
        self.metrics = metrics

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        self.model.predict(X)

    def evaluate(self, X, y):
        pred = self.predict(X)
        # metrics on pred, y 
        pass